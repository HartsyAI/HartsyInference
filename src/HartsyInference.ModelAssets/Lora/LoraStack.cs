using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;

namespace HartsyInference.ModelAssets.Lora;

/// <summary>What a stack does with a unit it cannot apply: skip it and report the omission, or refuse the whole stack.</summary>
public enum LoraPartialPolicy
{
    /// <summary>Apply every unit that fits, skip the rest, and report exactly which were skipped. The default.</summary>
    Allow,

    /// <summary>Refuse the stack, naming the units it cannot apply, rather than produce a partly applied LoRA.</summary>
    Refuse,
}

/// <summary>Composes one or more LoRAs into a single weight-space delta and applies it to a model's weight dictionary. Use one stack per model component (UNet / Transformer / ClipL / ClipG / TextEncoder2) — each ApplyTo call walks the stacked LoRAs and produces freshly-allocated owned tensors that replace the borrowed mmap entries in the dictionary. The stack owns those new tensors; dispose the stack only after the model is no longer used. An fp8 target is dequantized, merged in F32, and requantized back to fp8 with a recomputed scale (ComfyUI's approach) rather than rejected, so the weight stays on the native fp8 GEMM path; an int8_tensorwise (± ConvRot) target takes the same dequant-merge-requant round trip with a fresh per-row scale, so it stays packed on the resident IMMA path instead of doubling to BF16. A block-quantized target (GGUF, nvfp4) keeps its packed bytes and carries the delta as a <see cref="LowRankAdjunct"/> the GEMM adds at runtime — those codecs have no quantizer to write a merged result back with. Full-weight .diff/.diff_b deltas (Comfy-style Wan repacks) apply through the same passes as W' = W + strength·diff.</summary>
public sealed class LoraStack : IDisposable
{
    private readonly List<Entry> _entries = [];
    private readonly List<Tensor> _ownedMerged = [];
    private readonly List<LoraFile> _ownedFiles = [];
    private int _disposed;

    /// <summary>Whether a unit the stack cannot apply is skipped and reported, or refuses the stack. The engine takes it from the
    /// <c>lora.partialApplication</c> knob.</summary>
    public LoraPartialPolicy PartialPolicy { get; set; } = LoraPartialPolicy.Allow;

    /// <summary>Whether an int8 target is requantized after the merge or kept as it is and patched at runtime. The default keeps the image and video behavior.</summary>
    public LoraInt8Policy Int8Policy { get; init; } = LoraInt8Policy.MergeAndRequantize;

    /// <summary>What every <see cref="ApplyTo"/> call on this stack did, summed over the calls. The counts measure different
    /// units, so they are kept apart; see <see cref="ApplyReport"/>. A stack applied to several components sums its counts across them.</summary>
    public ApplyReport Report { get; private set; }

    /// <summary>Counts from <see cref="ApplyTo"/>, each in the unit its name says. Source units are LoRA layers or full-weight
    /// diffs. Destination tensors are weights written into the dictionary, and a fused group shares one. Fused slices are source
    /// units that landed as a row window of a fused weight.</summary>
    /// <param name="Applied">Source units merged into a weight or attached to it as a runtime term.</param>
    /// <param name="DestinationTensors">Weight tensors written into the dictionary.</param>
    /// <param name="FusedSliceUnits">Of <paramref name="Applied"/>, the units that landed as a row slice of a fused weight.</param>
    /// <param name="SkippedMissing">Source units whose target weight the dictionary does not hold.</param>
    /// <param name="SkippedShape">Source units skipped because their shape does not match the checkpoint's weight.</param>
    /// <param name="ZeroStrengthMatched">Source units at zero strength whose target exists. They are bypassed, never computed.</param>
    public readonly record struct ApplyReport(int Applied, int DestinationTensors, int FusedSliceUnits,
        int SkippedMissing, int SkippedShape, int ZeroStrengthMatched)
    {
        /// <summary>Adds another call's counts to these.</summary>
        public ApplyReport Add(ApplyReport other) => new(
            Applied + other.Applied,
            DestinationTensors + other.DestinationTensors,
            FusedSliceUnits + other.FusedSliceUnits,
            SkippedMissing + other.SkippedMissing,
            SkippedShape + other.SkippedShape,
            ZeroStrengthMatched + other.ZeroStrengthMatched);
    }

    /// <summary>Adds a LoRA to the stack. The LoraFile remains owned by the caller — keep it alive at least until ApplyTo has been called for every target component.</summary>
    /// <param name="tencStrength">Strength for text-encoder targets; defaults to <paramref name="strength"/>, matching SwarmUI's <c>strength_clip</c> falling back to <c>strength_model</c>.</param>
    public void Add(LoraFile file, float strength = 1.0f, float? tencStrength = null)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(file);
        _entries.Add(new Entry(file, strength, tencStrength ?? strength));
    }

    /// <summary>Adds a LoRA whose layers are switched by <paramref name="gate"/>: every layer is carried as a runtime adjunct
    /// term that a GEMM adds only while the gate is enabled, on every weight dtype, never merged into the weights.</summary>
    /// <remarks>Use this for a LoRA that must be live for some calls and absent for others on the same weights. A full-weight
    /// <c>.diff</c> is a dense addition with no way to switch it, so a file carrying one is refused here, by name.</remarks>
    /// <param name="borrowFactors">Attach each F32 matrix of the file as a view of the file's own host bytes instead of a copy, so
    /// that a large adapter is not held on the host twice. The file must then stay open for as long as the weights this stack patches
    /// are used. A factor of another type or rank is still converted into a copy.</param>
    public void AddGated(LoraFile file, AdjunctGate gate, float strength = 1.0f, bool borrowFactors = false)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(file);
        ArgumentNullException.ThrowIfNull(gate);
        if (file.FullWeightDiffs.Count > 0)
        {
            throw new NotSupportedException(
                $"LoRA '{Path.GetFileName(file.FilePath)}' carries {file.FullWeightDiffs.Count} full-weight diffs, which are "
                + "dense additions and cannot be gated. Gate only low-rank adapters.");
        }
        _entries.Add(new Entry(file, strength, strength, gate, borrowFactors));
    }

    /// <summary>Opens a LoRA safetensors file and adds it to the stack in one call. The stack takes ownership of the loaded file and disposes it when the stack itself is disposed.</summary>
    /// <param name="tencStrength">Strength for text-encoder targets; defaults to <paramref name="strength"/>.</param>
    public void AddFromPath(string filePath, float strength = 1.0f, float? tencStrength = null)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        LoraFile file = LoraFile.Load(filePath);
        _ownedFiles.Add(file);
        _entries.Add(new Entry(file, strength, tencStrength ?? strength));
    }

    /// <summary>Convenience entry point that applies the stack to multiple component weight dictionaries in one call. Pass null for components the model does not have (e.g., a Flux pipeline has no clipG). Returns the total number of weights modified across all components.</summary>
    public int ApplyToWeights(
        IBackend backend,
        IDictionary<string, Tensor>? unetWeights = null,
        IDictionary<string, Tensor>? transformerWeights = null,
        IDictionary<string, Tensor>? clipLWeights = null,
        IDictionary<string, Tensor>? clipGWeights = null,
        IDictionary<string, Tensor>? textEncoder2Weights = null,
        IReadOnlyDictionary<string, string>? transformerNativeNames = null)
    {
        if (unetWeights is null) HandleUnservedTarget(LoraTarget.UNet);
        if (transformerWeights is null) HandleUnservedTarget(LoraTarget.Transformer);
        if (clipLWeights is null) HandleUnservedTarget(LoraTarget.ClipL);
        if (clipGWeights is null) HandleUnservedTarget(LoraTarget.ClipG);
        if (textEncoder2Weights is null) HandleUnservedTarget(LoraTarget.TextEncoder2);

        int total = 0;
        if (unetWeights is not null) total += ApplyTo(unetWeights, LoraTarget.UNet, backend);
        if (transformerWeights is not null) total += ApplyTo(transformerWeights, LoraTarget.Transformer, backend, transformerNativeNames);
        if (clipLWeights is not null) total += ApplyTo(clipLWeights, LoraTarget.ClipL, backend);
        if (clipGWeights is not null) total += ApplyTo(clipGWeights, LoraTarget.ClipG, backend);
        if (textEncoder2Weights is not null) total += ApplyTo(textEncoder2Weights, LoraTarget.TextEncoder2, backend);
        return total;
    }

    /// <summary>Warns, or under <see cref="LoraPartialPolicy.Refuse"/> throws, when the stack holds units at a non-zero strength
    /// for a component the caller passed no dictionary for.</summary>
    /// <remarks>Silence here is the same failure the zero-match refusal exists for, one component down: the LoRA
    /// applies to the parts the recipe DID pass, the generation succeeds, and the missing arm reads as a weak LoRA.
    /// By default it warns rather than throws, because a LoRA legitimately carrying a text-encoder arm is not a reason to
    /// refuse a pipeline that only exposes its transformer. An arm at zero strength is not applied by choice, so it is skipped.</remarks>
    private void HandleUnservedTarget(LoraTarget target)
    {
        List<string> units = [];
        foreach (Entry entry in _entries)
        {
            if (entry.StrengthFor(target) == 0f) continue;
            foreach (LoraLayer layer in entry.File.Layers)
            {
                if (layer.Target == target) units.Add(layer.TargetKey);
            }
            foreach (LoraFullWeightDiff diff in entry.File.FullWeightDiffs)
            {
                if (diff.Target == target) units.Add(diff.TargetKey);
            }
        }
        if (units.Count == 0)
        {
            return;
        }
        if (PartialPolicy == LoraPartialPolicy.Refuse)
        {
            throw new NotSupportedException(
                $"LoRA units for {target} cannot all be applied: {units.Count} unit(s) target a component this pipeline "
                + $"does not expose, the first is '{units[0]}'. lora.partialApplication=refuse rejects a partly applied "
                + "LoRA; remove it, or use a LoRA trained for this model.");
        }
        Logs.Warning($"{units.Count} LoRA layer(s) target {target}, which this pipeline did not pass a weight "
            + "dictionary for; that part of the LoRA is not applied.");
    }

    /// <summary>Merges every stacked LoRA layer matching the given target into the weight dictionary. Replaces affected entries with freshly-allocated owned tensors. Returns the number of weights modified.</summary>
    /// <param name="nativeNames">Only for kohya <c>lora_unet_</c> layers that name modules by weight path: maps each checkpoint weight name to the key it holds in <paramref name="weights"/> when the loader renamed keys. Null means the dictionary keys are the model's own names.</param>
    public int ApplyTo(IDictionary<string, Tensor> weights, LoraTarget target, IBackend backend,
        IReadOnlyDictionary<string, string>? nativeNames = null)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(backend);

        // Presence decides whether a zero-strength layer counts as matched, by the same rule the merge uses to find its target.
        bool IsPresent(string key) =>
            weights.ContainsKey(key) || FusedProjectionLayouts.TryResolve(key, weights.ContainsKey, out _, out _, out _);
        Dictionary<string, List<(LoraLayer layer, float strength)>> grouped = [];
        Dictionary<string, List<(LoraLayer layer, float strength, AdjunctGate gate, bool borrow)>> gated = [];
        KohyaUnderscoreIndex? kohyaIndex = null;
        int zeroStrength = 0;
        foreach (Entry entry in _entries)
        {
            float strength = entry.StrengthFor(target);
            foreach (LoraLayer source in entry.File.Layers)
            {
                if (source.Target != target) continue;
                LoraLayer layer = source;
                if (source.KohyaModuleName is not null)
                {
                    kohyaIndex ??= nativeNames is null
                        ? KohyaUnderscoreIndex.Build(weights.Keys)
                        : KohyaUnderscoreIndex.Build(nativeNames.Where(kv => weights.ContainsKey(kv.Value)));
                    // An unresolved module keeps its source name, so the missing-target warning below reports it.
                    if (kohyaIndex.TryResolve(source.KohyaModuleName, out string resolvedKey))
                    {
                        layer = source.WithResolvedTarget(resolvedKey);
                    }
                }
                // Zero strength is absent: nothing is computed, merged, or attached for it. It still counts as matched when
                // its target exists, so a LoRA whose only matches are zero is not refused as matching nothing.
                if (strength == 0f)
                {
                    if (IsPresent(layer.TargetKey)) zeroStrength++;
                    continue;
                }
                if (entry.Gate is { } gate)
                {
                    if (!gated.TryGetValue(layer.TargetKey, out List<(LoraLayer, float, AdjunctGate, bool)>? gatedList))
                    {
                        gatedList = [];
                        gated[layer.TargetKey] = gatedList;
                    }
                    gatedList.Add((layer, strength, gate, entry.BorrowFactors));
                    continue;
                }
                if (!grouped.TryGetValue(layer.TargetKey, out List<(LoraLayer, float)>? list))
                {
                    list = [];
                    grouped[layer.TargetKey] = list;
                }
                list.Add((layer, strength));
            }
        }

        // Refused before any merge writes into the dictionary, so a refused adapter leaves the weights it was given untouched.
        RefuseUnmatchedGatedTargets(gated, weights, target);
        int skippedMissing = 0, skippedShape = 0, units = 0, fusedUnits = 0;
        // Every target this call could not apply, by its canonical key, so a refusal can name it.
        List<string> omitted = [];
        // Each write lands in pending and reaches the dictionary only after every group has validated, so a refusal partway
        // through leaves the caller's weights exactly as it found them. Current reads a pending write ahead of the dictionary.
        Dictionary<string, Tensor> pending = [];
        Tensor Current(string key)
        {
            if (pending.TryGetValue(key, out Tensor? written)) return written;
            return weights[key];
        }
        // Adjunct terms are collected per key and attached ONCE at the end: a key can take deltas from both the
        // direct pass and the fused-slice pass, and attaching twice would drop the first attachment's terms.
        Dictionary<string, List<LowRankAdjunctTerm>> adjuncts = [];
        Dictionary<string, List<(int SliceIndex, int SliceCount, LoraLayer Layer, float Strength)>> fusedPending = [];
        foreach ((string canonicalKey, List<(LoraLayer layer, float strength)> deltas) in grouped)
        {
            if (!weights.TryGetValue(canonicalKey, out Tensor? baseW))
            {
                // Fused-QKV fallback: fp8 builds of Flux-lineage checkpoints keep attention fused
                // (attn.qkv / attn.add_qkv) while LoRA canonical keys are the split names. Without this, every
                // attention delta silently missed on those builds and the LoRA came out visibly weakened.
                if (FusedProjectionLayouts.TryResolve(canonicalKey, weights.ContainsKey,
                        out string fusedKey, out int sliceIndex, out int sliceCount))
                {
                    if (!fusedPending.TryGetValue(fusedKey, out List<(int, int, LoraLayer, float)>? slices))
                    {
                        slices = [];
                        fusedPending[fusedKey] = slices;
                    }
                    foreach ((LoraLayer layer, float strength) in deltas)
                    {
                        slices.Add((sliceIndex, sliceCount, layer, strength));
                    }
                    continue;
                }
                Logs.Warning($"LoRA target '{canonicalKey}' not present in {target} weights; skipping.");
                skippedMissing += deltas.Count;
                omitted.Add(canonicalKey);
                continue;
            }
            DType originalDtype = baseW.DType;
            if (originalDtype.IsFp8 && baseW.Shape.Rank != 2)
            {
                throw new HartsyInferenceException(
                    $"LoRA cannot merge into fp8 weight '{canonicalKey}': requantizing against a per-tensor scale needs "
                    + $"a 2-D Linear weight, got {baseW.Shape} ({originalDtype}).");
            }
            // A LoRA trained against a DIFFERENT build of the same architecture reaches here with the right key and
            // the wrong shape — MiniMax-H3's Turbo LoRA carries the unpruned [96768, 2688] adaln projection while a
            // pruned build stores the [96768, 8] curve-table form. AccumulateDelta would hand that straight to
            // backend.Add against a smaller destination, so the mismatch has to be caught here.
            (LoraLayer badLayer, float _) = deltas.Find(d => !DeltaShapeMatches(d.layer, baseW));
            if (badLayer is not null)
            {
                Logs.Warning($"LoRA delta for '{canonicalKey}' is "
                    + $"[{badLayer.Delta.OutFeatures}, {badLayer.Delta.InFeatures}] but the checkpoint's weight is "
                    + $"{baseW.Shape} — this LoRA was trained against a different build of this architecture; "
                    + "skipping this weight.");
                skippedShape += deltas.Count;
                omitted.Add(canonicalKey);
                continue;
            }

            if (RequiresRuntimeAdjunct(baseW))
            {
                List<LowRankAdjunctTerm> terms = AdjunctTermsFor(adjuncts, canonicalKey);
                foreach ((LoraLayer layer, float strength) in deltas)
                {
                    terms.Add(BuildAdjunctTerm(backend, layer.Delta, strength, canonicalKey, baseW, 0, baseW.Shape[0]));
                }
                units += deltas.Count;
                continue;
            }

            Tensor accumF32 = DequantForMerge(baseW, canonicalKey);
            try
            {
                foreach ((LoraLayer layer, float strength) in deltas)
                {
                    AccumulateDelta(backend, accumF32, layer.Delta, strength);
                }

                pending[canonicalKey] = FinalizeMerged(accumF32, baseW, canonicalKey);
                units += deltas.Count;
            }
            catch
            {
                accumF32.Dispose();
                throw;
            }
        }

        foreach ((string fusedKey, List<(int SliceIndex, int SliceCount, LoraLayer Layer, float Strength)> slices) in fusedPending)
        {
            Tensor fusedBase = Current(fusedKey);
            long sliceRows = fusedBase.Shape[0] / slices[0].SliceCount;
            bool anyBad = slices.Exists(sl =>
                fusedBase.Shape.Rank != 2 || fusedBase.Shape[0] % sl.SliceCount != 0
                || sl.Layer.Delta.OutFeatures != sliceRows || sl.Layer.Delta.InFeatures != fusedBase.Shape[1]);
            if (anyBad)
            {
                Logs.Warning($"LoRA fused-slice merge into '{fusedKey}' skipped: delta shapes do not tile the fused weight {fusedBase.Shape}.");
                skippedShape += slices.Count;
                omitted.Add(fusedKey);
                continue;
            }
            (int _, int _, LoraLayer doraLayer, float _) = slices.Find(sl => sl.Layer.Delta.DoraScale is not null);
            if (doraLayer is not null)
            {
                // The magnitude vector describes the adapter's own rows. On the output axis those are a window of the
                // fused weight and could be handled; on the input axis the normalizer is a column norm over ALL rows
                // of the weight, which a slice cannot supply, and picking the branch is the file's choice, not ours.
                throw new NotSupportedException(
                    $"LoRA for '{fusedKey}' is a DoRA adapter targeting one slice of a fused projection. Its magnitude "
                    + "rescaling is defined over the whole weight, so it cannot be applied to a slice of one. Use a "
                    + "build of this model that keeps the projection split, or a plain LoRA.");
            }
            if (RequiresRuntimeAdjunct(fusedBase))
            {
                List<LowRankAdjunctTerm> terms = AdjunctTermsFor(adjuncts, fusedKey);
                foreach ((int sliceIndex, int _, LoraLayer layer, float strength) in slices)
                {
                    terms.Add(BuildAdjunctTerm(backend, layer.Delta, strength, fusedKey, fusedBase,
                        sliceIndex * sliceRows, sliceRows));
                }
                units += slices.Count;
                fusedUnits += slices.Count;
                continue;
            }
            Tensor accumF32 = DequantForMerge(fusedBase, fusedKey);
            try
            {
                foreach ((int sliceIndex, int _, LoraLayer layer, float strength) in slices)
                {
                    AccumulateDeltaIntoRows(backend, accumF32, layer.Delta, strength, sliceIndex * sliceRows);
                }
                pending[fusedKey] = FinalizeMerged(accumF32, fusedBase, fusedKey);
                units += slices.Count;
                fusedUnits += slices.Count;
            }
            catch
            {
                accumF32.Dispose();
                throw;
            }
        }

        // Full-weight .diff/.diff_b deltas (Comfy-style Wan repacks): W' = W + strength·diff, no decomposition.
        // Bias and weight diffs on the same module carry different canonical keys, so they never collide here, and a
        // key can never collide with the low-rank pass above (.weight low-rank targets are linears, .weight diffs
        // are norms). No fused-QKV fallback: Wan checkpoints keep attention split, and a miss warns by name.
        Dictionary<string, List<(Tensor Diff, float Strength)>> diffGrouped = [];
        foreach (Entry entry in _entries)
        {
            float strength = entry.StrengthFor(target);
            foreach (LoraFullWeightDiff diff in entry.File.FullWeightDiffs)
            {
                if (diff.Target != target) continue;
                if (strength == 0f)
                {
                    if (weights.ContainsKey(diff.TargetKey)) zeroStrength++;
                    continue;
                }
                if (!diffGrouped.TryGetValue(diff.TargetKey, out List<(Tensor, float)>? list))
                {
                    list = [];
                    diffGrouped[diff.TargetKey] = list;
                }
                list.Add((diff.Diff, strength));
            }
        }
        foreach ((string canonicalKey, List<(Tensor Diff, float Strength)> deltas) in diffGrouped)
        {
            if (!weights.ContainsKey(canonicalKey))
            {
                Logs.Warning($"LoRA full-weight diff target '{canonicalKey}' not present in {target} weights; skipping.");
                skippedMissing += deltas.Count;
                omitted.Add(canonicalKey);
                continue;
            }
            Tensor baseW = Current(canonicalKey);
            DType originalDtype = baseW.DType;
            if (originalDtype.IsFp8 && baseW.Shape.Rank != 2)
            {
                throw new HartsyInferenceException(
                    $"LoRA cannot merge into fp8 weight '{canonicalKey}': requantizing against a per-tensor scale needs "
                    + $"a 2-D Linear weight, got {baseW.Shape} ({originalDtype}).");
            }
            if (deltas.Exists(d => d.Diff.Shape != baseW.Shape))
            {
                Logs.Warning($"LoRA full-weight diff for '{canonicalKey}' does not match the checkpoint's weight shape "
                    + $"{baseW.Shape} — this LoRA was trained against a different build of this architecture; "
                    + "skipping this weight.");
                skippedShape += deltas.Count;
                omitted.Add(canonicalKey);
                continue;
            }
            if (RequiresRuntimeAdjunct(baseW))
            {
                RequireRank2AdjunctTarget(baseW, canonicalKey);
                List<LowRankAdjunctTerm> terms = AdjunctTermsFor(adjuncts, canonicalKey);
                foreach ((Tensor diff, float strength) in deltas)
                {
                    // A full-weight diff IS the delta, so it becomes a rank-full term: one GEMM, no factorization.
                    Tensor diffF32 = OwnF32Copy(diff);
                    terms.Add(new LowRankAdjunctTerm { Down = diffF32, Scale = strength });
                }
                units += deltas.Count;
                continue;
            }
            Tensor accumF32 = DequantForMerge(baseW, canonicalKey);
            try
            {
                foreach ((Tensor diff, float strength) in deltas)
                {
                    Tensor diffF32 = diff.CastTo(DType.F32);
                    try
                    {
                        backend.Scale(diffF32, diffF32, strength);
                        backend.Add(accumF32, accumF32, diffF32);
                    }
                    finally
                    {
                        diffF32.Dispose();
                    }
                }

                pending[canonicalKey] = FinalizeMerged(accumF32, baseW, canonicalKey);
                units += deltas.Count;
            }
            catch
            {
                accumF32.Dispose();
                throw;
            }
        }

        // Gated layers never merge: each becomes a runtime term switched by its entry's gate, attached alongside any
        // ungated terms of the same key. Their targets were checked before any merge ran, so each one is present here.
        foreach ((string canonicalKey, List<(LoraLayer layer, float strength, AdjunctGate gate, bool borrow)> deltas) in gated)
        {
            Tensor gatedBase = Current(canonicalKey);
            List<LowRankAdjunctTerm> terms = AdjunctTermsFor(adjuncts, canonicalKey);
            foreach ((LoraLayer layer, float strength, AdjunctGate gate, bool borrow) in deltas)
            {
                terms.Add(BuildAdjunctTerm(backend, layer.Delta, strength, canonicalKey, gatedBase, 0, gatedBase.Shape[0], gate, borrow));
            }
            units += deltas.Count;
        }

        foreach ((string canonicalKey, List<LowRankAdjunctTerm> terms) in adjuncts)
        {
            pending[canonicalKey] = AttachAdjunct(Current(canonicalKey), terms, canonicalKey);
        }

        // Refused before any write: a partly applied LoRA is a wrong result that looks right, so the policy can reject it outright.
        if (PartialPolicy == LoraPartialPolicy.Refuse && omitted.Count > 0)
        {
            throw new NotSupportedException(
                $"LoRA units for {target} cannot all be applied: {omitted.Count} unit(s) have no matching weight or a different "
                + $"shape, the first is '{omitted[0]}'. lora.partialApplication=refuse rejects a partly applied LoRA; remove it, "
                + "or use a LoRA trained for this model.");
        }

        // Every group has validated, so the writes commit together. Nothing above has touched the caller's dictionary.
        foreach ((string canonicalKey, Tensor written) in pending)
        {
            weights[canonicalKey] = written;
        }

        int requested = units + skippedMissing + skippedShape;
        Report = Report.Add(new ApplyReport(units, pending.Count, fusedUnits, skippedMissing, skippedShape, zeroStrength));
        if (requested > 0 || zeroStrength > 0)
        {
            // The counts measure different things, so each is reported on its own. A partially applied LoRA still generates,
            // so the skipped counts matter most: a silent skip reads as success while the LoRA does only part of its job.
            string zero = zeroStrength > 0 ? $", {zeroStrength} at zero strength" : "";
            Logs.Info($"Applied {units} of {requested} LoRA units to {target}: {pending.Count} weight tensors written, "
                + $"{fusedUnits} units as fused slices, {skippedMissing} with no matching weight, {skippedShape} on shape mismatch{zero}.");
        }
        return pending.Count;
    }

    /// <summary>Whether this weight is a packed ComfyUI <c>int8_tensorwise</c> Linear (± ConvRot) that can take the dequant-merge-requant round trip.</summary>
    private static bool IsInt8Tensorwise(Tensor weight) =>
        weight.DType == DType.I8 && weight.QuantInfo is { Format: "int8_tensorwise", RowScale: not null };

    /// <summary>Whether this weight's delta must live on the weight at runtime instead of being merged into it.</summary>
    /// <remarks>Block-quantized formats, and int8_tensorwise under <see cref="LoraInt8Policy.RuntimeAdjunct"/>. The classic GGUF codecs
    /// an H3/Wan community build uses (Q4_0/Q5_0/Q5_1) have no quantizer at all, and even where one exists, requantizing a merged result
    /// degrades the base as well as the LoRA. fp8 and, by default, int8_tensorwise are excluded on purpose: both have a working
    /// requantizer, and the round trip keeps them on their native packed GEMM path — which is also what ComfyUI does for those two.</remarks>
    private bool RequiresRuntimeAdjunct(Tensor weight)
        => weight.DType.IsQuantized || weight.QuantInfo is { BlockScale: not null }   // block scales have no requantizer
            || (Int8Policy == LoraInt8Policy.RuntimeAdjunct && IsInt8Tensorwise(weight));

    /// <summary>Refuses a block-quantized target that is not a 2-D Linear weight — a quantized rank-4 convolution has no GEMM to hang an adjunct off.</summary>
    private static void RequireRank2AdjunctTarget(Tensor baseW, string canonicalKey)
    {
        if (baseW.Shape.Rank != 2)
        {
            throw new NotSupportedException(
                $"LoRA cannot patch '{canonicalKey}': it is a {baseW.DType.Name} {baseW.Shape} weight, and a runtime "
                + "LoRA adjunct applies only to 2-D Linear weights. Use a dense build of this model with LoRAs.");
        }
    }

    /// <summary>Refuses a delta that cannot ride as a runtime adjunct on <paramref name="baseW"/>: a non-2-D weight, or a DoRA delta, whose
    /// magnitude rescaling is not additive. Called before any merge, so a gated adapter is refused before the ungated ones write.</summary>
    private static void RequireAdjunctable(LoraDelta delta, Tensor baseW, string canonicalKey)
    {
        RequireRank2AdjunctTarget(baseW, canonicalKey);
        if (delta.DoraScale is not null)
        {
            // DoRA rescales the whole (W + ΔW) row-wise, so it is not an additive term and cannot be carried here.
            throw new NotSupportedException(
                $"LoRA '{canonicalKey}' is a DoRA adapter, whose magnitude rescaling is not additive, so it cannot be applied "
                + $"as a runtime adjunct to this {baseW.DType.Name} {baseW.Shape} weight. A DoRA adapter needs its weight merged "
                + "into a build that holds the dense weight.");
        }
    }

    private static List<LowRankAdjunctTerm> AdjunctTermsFor(Dictionary<string, List<LowRankAdjunctTerm>> adjuncts, string key)
    {
        if (!adjuncts.TryGetValue(key, out List<LowRankAdjunctTerm>? terms))
        {
            terms = [];
            adjuncts[key] = terms;
        }
        return terms;
    }

    /// <summary>Builds one runtime term for <paramref name="delta"/>, zero-padded to the fused weight's full row count when it covers only a slice of it.</summary>
    /// <remarks>Padding rather than carrying a row offset is what keeps the term usable by the windowed GEMM path:
    /// <c>LinearWeightRows</c> narrows the up matrix with the window and takes the down matrix whole, which only works
    /// if the up matrix is indexed by the same rows the weight is. At LoRA ranks the padded rows cost nothing.</remarks>
    private LowRankAdjunctTerm BuildAdjunctTerm(IBackend backend, LoraDelta delta, float strength, string canonicalKey,
        Tensor baseW, long rowOffset, long rowCount, AdjunctGate? gate = null, bool borrow = false)
    {
        RequireAdjunctable(delta, baseW, canonicalKey);
        long fullRows = baseW.Shape[0];
        if (delta is StandardLoraDelta standard)
        {
            Tensor down = OwnF32Flattened(standard.Down, borrow);
            Tensor up = PadRowsToFull(OwnF32Flattened(standard.Up, borrow), fullRows, rowOffset, rowCount);
            return new LowRankAdjunctTerm { Down = down, Up = up, Scale = strength * delta.Scale, Gate = gate };
        }
        // LoHa/LoKr have no low-rank pair to carry, so their ΔW materializes once here and rides as a rank-full term.
        Tensor full = delta.ComputeF32(backend);
        _ownedMerged.Add(full);
        return new LowRankAdjunctTerm
        {
            Down = PadRowsToFull(full, fullRows, rowOffset, rowCount),
            Scale = strength * delta.Scale,
            Gate = gate,
        };
    }

    /// <summary>Replaces the dictionary entry with a new tensor aliasing the same bytes and carrying <paramref name="terms"/>, registering it as stack-owned.</summary>
    private Tensor AttachAdjunct(Tensor baseW, List<LowRankAdjunctTerm> terms, string canonicalKey)
    {
        LowRankAdjunct adjunct = new() { Terms = terms };
        adjunct.Validate(baseW.Shape[0], baseW.Shape[1], canonicalKey);
        Tensor patched = baseW.WithLowRankAdjunct(adjunct);
        _ownedMerged.Add(patched);
        return patched;
    }

    /// <summary>Returns a stack-owned F32 matrix of <paramref name="source"/> with its trailing axes folded into the columns: a copy,
    /// or with <paramref name="borrow"/>, for a source that already is an F32 matrix, a view of its host bytes.</summary>
    private Tensor OwnF32Flattened(Tensor source, bool borrow)
    {
        if (borrow && source.DType == DType.F32 && source.Shape.Rank == 2)
        {
            // A view, not the source: a backend caches it apart from the file's tensor, as it did the copy, and disposing the stack
            // leaves the file's bytes alone.
            Tensor view = source.Reshape(source.Shape);
            _ownedMerged.Add(view);
            return view;
        }
        Tensor f32 = source.CastTo(DType.F32);
        if (f32.Shape.Rank == 2)
        {
            _ownedMerged.Add(f32);
            return f32;
        }
        try
        {
            Tensor flat = new(new TensorShape(f32.Shape[0], f32.Shape.ElementCount / f32.Shape[0]), DType.F32);
            f32.AsReadOnlySpan<float>().CopyTo(flat.AsSpan<float>());
            _ownedMerged.Add(flat);
            return flat;
        }
        finally
        {
            f32.Dispose();
        }
    }

    /// <summary>Returns a stack-owned F32 copy of <paramref name="source"/>, shape unchanged.</summary>
    private Tensor OwnF32Copy(Tensor source)
    {
        Tensor f32 = source.CastTo(DType.F32);
        _ownedMerged.Add(f32);
        return f32;
    }

    /// <summary>Grows a slice-sized matrix to the fused weight's full row count, zero outside the slice; returns it unchanged when it already spans every row.</summary>
    private Tensor PadRowsToFull(Tensor sliceRows, long fullRows, long rowOffset, long rowCount)
    {
        if (rowOffset == 0 && rowCount == fullRows)
        {
            return sliceRows;
        }
        long columns = sliceRows.Shape[1];
        Tensor padded = new(new TensorShape(fullRows, columns), DType.F32);
        try
        {
            Span<float> destination = padded.AsSpan<float>();
            destination.Clear();
            sliceRows.AsReadOnlySpan<float>().CopyTo(destination[(int)(rowOffset * columns)..]);
            _ownedMerged.Add(padded);
            return padded;
        }
        catch
        {
            padded.Dispose();
            throw;
        }
    }

    /// <summary>Produces the owned F32 accumulator a merge mutates in place, refusing by name any quantized format that cannot be requantized afterwards.</summary>
    private static Tensor DequantForMerge(Tensor baseW, string canonicalKey)
    {
        if (IsInt8Tensorwise(baseW))
        {
            QuantWeightInfo info = baseW.QuantInfo!;
            using Tensor bf16 = Int8ConvRotCodec.DequantToBf16(baseW, info.RowScale!, info.ConvRotGroupSize);
            return bf16.CastTo(DType.F32);
        }
        if (baseW.DType == DType.I8)
        {
            // DType.I8 has IsQuantized false, so without this the merge dies in CastTo's raw "I8 → F32" throw.
            throw new NotSupportedException(
                $"LoRA weights can't be merged into int8 weight '{canonicalKey}': it carries "
                + (baseW.QuantInfo is null ? "no quantization descriptor, so its dequant scale is unknowable."
                    : $"unsupported quantization format '{baseW.QuantInfo.Format}'.")
                + " Use a BF16/fp8_scaled build of this model with LoRAs, or remove the LoRA.");
        }
        // CastTo folds Fp8ScaleFactor into the values and returns factor 1.0, so the merge stays quant-unaware.
        return baseW.CastTo(DType.F32);
    }

    /// <summary>Converts the merged F32 accumulator back to the base weight's storage form, registers the result (and any companion scale) as stack-owned, and disposes the accumulator when it is not itself the result.</summary>
    private Tensor FinalizeMerged(Tensor accumF32, Tensor baseW, string canonicalKey)
    {
        Tensor finalTensor;
        if (IsInt8Tensorwise(baseW))
        {
            if (baseW.Shape.Rank != 2)
            {
                // Reachable only since convolution targets were allowed through. ConvRot's rotation is defined
                // over a 2-D weight's rows and its codec refuses anything else — correctly, but with a message
                // about its own contract rather than the user's situation.
                accumF32.Dispose();
                throw new NotSupportedException(
                    $"'{canonicalKey}' is an int8 convolution weight. The ConvRot rotation a LoRA merge has to "
                    + "reverse and reapply is defined over a 2-D weight, so it cannot be repacked at rank "
                    + $"{baseW.Shape.Rank}. Use a BF16/fp8 build of this model with convolution LoRAs.");
            }
            finalTensor = RequantizeF32ToInt8ConvRot(accumF32, baseW.QuantInfo!);
        }
        else if (baseW.DType.IsFp8)
        {
            finalTensor = CheckpointConvertUtils.QuantizeF32ToFp8Scaled(accumF32, canonicalKey);
            // A weight-side LoRA must not change activation scaling: the input scale is carried, not recomputed.
            finalTensor.Fp8InputScaleFactor = baseW.Fp8InputScaleFactor;
            // Nor its route: a weight kept off the native fp8 GEMM (a full_precision_matrix_mult layer, a text encoder's)
            // stays off it once merged.
            finalTensor.SkipNativeFp8Gemm = baseW.SkipNativeFp8Gemm;
        }
        else
        {
            finalTensor = baseW.DType == DType.F32 ? accumF32 : accumF32.CastTo(baseW.DType);
        }
        if (!ReferenceEquals(finalTensor, accumF32))
        {
            accumF32.Dispose();
        }
        _ownedMerged.Add(finalTensor);
        return finalTensor;
    }

    /// <summary>Packs the merged rows back into ConvRot storage through <see cref="Int8ConvRotCodec.QuantizeFromF32"/> and re-attaches the descriptor. The fresh RowScale is stack-owned, unlike the base weight's, which is borrowed from the loader.</summary>
    private Tensor RequantizeF32ToInt8ConvRot(Tensor accumF32, QuantWeightInfo info)
    {
        (Tensor quantized, Tensor rowScale) = Int8ConvRotCodec.QuantizeFromF32(accumF32, info.ConvRotGroupSize);
        quantized.QuantInfo = new QuantWeightInfo
        {
            Format = info.Format,
            RowScale = rowScale,
            ConvRotGroupSize = info.ConvRotGroupSize,
            FullPrecisionMatMul = info.FullPrecisionMatMul,
        };
        _ownedMerged.Add(rowScale);
        return quantized;
    }

    /// <summary>Whether this layer's ΔW is the shape of the weight it would be added to.
    /// <para>Rank 2 is a Linear; rank 4 is a convolution, where the delta arrives flattened to
    /// <c>[out, in·kh·kw]</c>. Those are the SAME memory in row-major order — element <c>(o, i, kh, kw)</c> of the
    /// weight sits at the same offset as <c>(o, i·kh·kw + …)</c> of the delta — so the add lands on the right
    /// elements once the shapes are made to agree. Anything else is refused.</para></summary>
    private static bool DeltaShapeMatches(LoraLayer layer, Tensor baseW) =>
        baseW.Shape.Rank is 2 or 4 && layer.Delta.MatchesShape(baseW);

    /// <summary>Refuses a gated adapter whose target the dictionary does not hold, or whose delta does not fit it. A gated adapter is
    /// applied whole: a missing target means the wrong checkpoint, and skipping it would leave a partial adapter that generates
    /// without complaint.</summary>
    private static void RefuseUnmatchedGatedTargets(
        Dictionary<string, List<(LoraLayer layer, float strength, AdjunctGate gate, bool borrow)>> gated,
        IDictionary<string, Tensor> weights, LoraTarget target)
    {
        foreach ((string canonicalKey, List<(LoraLayer layer, float strength, AdjunctGate gate, bool borrow)> deltas) in gated)
        {
            if (!weights.TryGetValue(canonicalKey, out Tensor? gatedBase))
            {
                throw new HartsyInferenceException(
                    $"Gated LoRA target '{canonicalKey}' is not present in {target} weights. A gated adapter is applied "
                    + "whole, so this checkpoint is not the one it was trained for.");
            }
            foreach ((LoraLayer layer, float _, AdjunctGate _, bool _) in deltas)
            {
                if (!DeltaShapeMatches(layer, gatedBase))
                {
                    throw new HartsyInferenceException(
                        $"Gated LoRA delta for '{canonicalKey}' is [{layer.Delta.OutFeatures}, {layer.Delta.InFeatures}] but the "
                        + $"checkpoint's weight is {gatedBase.Shape}. A gated adapter is applied whole, so this LoRA was trained against a different build.");
                }
                RequireAdjunctable(layer.Delta, gatedBase, canonicalKey);
            }
        }
    }

    /// <summary>Folds one layer's ΔW into <paramref name="accumF32"/>, which holds the weight itself rather than a delta.</summary>
    /// <remarks>A DoRA adapter is not additive — the magnitude vector rescales the whole LoRA'd weight row- or
    /// column-wise — so it takes <see cref="LoraDoraDecompose"/> instead of the scale-and-add, and needs the base
    /// weight this accumulator already carries. Stacking several adapters on one weight applies them in sequence,
    /// each decomposing against the result of the last, which is what ComfyUI does patch by patch.</remarks>
    private static void AccumulateDelta(IBackend backend, Tensor accumF32, LoraDelta delta, float strength)
    {
        Tensor deltaF32 = delta.ComputeF32(backend);
        Tensor? flatView = null;
        try
        {
            if (delta.DoraScale is not null)
            {
                if (accumF32.Shape.Rank != 2)
                {
                    // The magnitude vector normalizes by a row norm of the weight-as-a-matrix. A convolution has no
                    // such matrix until it is flattened, and which axis the vector describes is the file's choice,
                    // not ours — so this is refused rather than guessed at.
                    throw new NotSupportedException(
                        "A DoRA adapter targets a convolution weight. Its magnitude rescaling is defined over a "
                        + "2-D weight, so it cannot be applied to a rank-4 one. Use a plain LoRA for this model.");
                }
                LoraDoraDecompose.Apply(accumF32, deltaF32, delta.DoraScale, delta.Scale, strength);
                return;
            }
            backend.Scale(deltaF32, deltaF32, strength * delta.Scale);
            // A convolution's ΔW arrives flattened to [out, in·kh·kw] while the weight is [out, in, kh, kw]. Same
            // bytes in the same order, so the add only needs the two to agree on a shape; the view costs nothing.
            Tensor addend = deltaF32;
            if (accumF32.Shape.Rank != deltaF32.Shape.Rank)
            {
                flatView = deltaF32.Reshape(accumF32.Shape);
                addend = flatView;
            }
            backend.Add(accumF32, accumF32, addend);
        }
        finally
        {
            flatView?.Dispose();
            deltaF32.Dispose();
        }
    }

    /// <summary>Like <see cref="AccumulateDelta"/> but adds ΔW into the row window [<paramref name="rowOffset"/>, rowOffset + delta.OutFeatures) of <paramref name="accumF32"/> — the fused-QKV slice merge. Host math: F32 tensors are host-resident at this point and the add is a one-time load-path cost.</summary>
    private static unsafe void AccumulateDeltaIntoRows(IBackend backend, Tensor accumF32, LoraDelta delta,
        float strength, long rowOffset)
    {
        Tensor deltaF32 = delta.ComputeF32(backend);
        try
        {
            float scale = strength * delta.Scale;
            long rows = deltaF32.Shape[0];
            long cols = deltaF32.Shape[1];
            float* dp = (float*)deltaF32.DataPointer;
            float* ap = (float*)accumF32.DataPointer;
            for (long r = 0; r < rows; r++)
            {
                long srcBase = r * cols;
                long dstBase = (rowOffset + r) * cols;
                for (long c = 0; c < cols; c++)
                {
                    ap[dstBase + c] += dp[srcBase + c] * scale;
                }
            }
        }
        finally
        {
            deltaF32.Dispose();
        }
    }

    /// <summary>Disposes every merged tensor allocated by ApplyTo and every LoraFile loaded via AddFromPath. Only call this after the model that consumed the merged weights is no longer in use.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        foreach (Tensor t in _ownedMerged)
        {
            t.Dispose();
        }
        _ownedMerged.Clear();
        foreach (LoraFile f in _ownedFiles)
        {
            f.Dispose();
        }
        _ownedFiles.Clear();
    }

    /// <summary>One stacked LoRA and the strengths it applies at, split the way SwarmUI splits them.</summary>
    private readonly record struct Entry(LoraFile File, float Strength, float TencStrength, AdjunctGate? Gate = null,
        bool BorrowFactors = false)
    {
        /// <summary>The strength this entry applies to <paramref name="target"/>: the text-encoder strength for every encoder component, the model strength for the diffusion body.</summary>
        public float StrengthFor(LoraTarget target) => target switch
        {
            LoraTarget.ClipL or LoraTarget.ClipG or LoraTarget.TextEncoder2 => TencStrength,
            _ => Strength,
        };
    }
}
