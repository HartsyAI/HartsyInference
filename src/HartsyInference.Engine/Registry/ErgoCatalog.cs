namespace HartsyInference.Engine.Registry;

/// <summary>The <c>ergo</c> catalog row: Amazon's Ergo (1.1T-parameter MoE, MXFP4 repo), pinned to the revision its files were read at.</summary>
internal static class ErgoCatalog
{
    /// <summary>Catalog id of the model.</summary>
    internal const string Id = "ergo";

    /// <summary>Builds the entry. It has no <see cref="CatalogEntry.Assets"/>, so the CLI never offers the 626 GB download for it.</summary>
    internal static CatalogEntry Build() => new()
    {
        // The engine runs a tiny Ergo checkpoint at parity with transformers; no real weight has been read, hence Structural and not CLI-drivable.
        Id = Id, Modality = Modality.Text, DisplayName = "Ergo (MXFP4)",
        Architecture = "64 layers: 512-key sliding-window attention with interleaved RoPE and NoPE global attention every 4th layer, per-head QK norm, "
            + "sandwich norms with learned residual gates, dense layer 0, then ReLU-squared MoE (256 routed, 8 active, per-expert output norm, shared expert with its own norm)",
        Status = ModelStatus.Structural, CliDrivable = false, HuggingFaceRepo = "Amazon-FMR/Ergo",
        Variants =
        [
            new CatalogVariant
            {
                Id = "mxfp4", DisplayName = "MXFP4 routed experts, BF16 dense", Flavor = null,
                Components = CatalogComponents.Backbone,
                Source = new CatalogShardSet
                {
                    Repo = "Amazon-FMR/Ergo", Revision = "746d7568105afa62f08e88f7632cef007897e1be",
                    TargetSubdir = $"LLM/{Id}", IndexFile = "model.safetensors.index.json",
                    FileCount = 65, TotalBytes = 626_061_868_552,
                    SupportFiles = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "LICENSE.md"],
                    Sha256ByFile = new Dictionary<string, string>
                    {
            ["model-00001-of-00065.safetensors"] = "26ba9f876dca26f015a5899f0cc4ae6e56bcda80379d4b715f6176dcaf130711",
            ["model-00002-of-00065.safetensors"] = "d5570345637384892ff08be15b0fb5cc9a15acccb4846a54f844bc09edc58719",
            ["model-00003-of-00065.safetensors"] = "9420f98fc352b18fba6f41684ad1286e483f291dc83058353be47cc76ce11f2b",
            ["model-00004-of-00065.safetensors"] = "4dae5f90a6879f85589ff1c1405d427f2083dec22fac0c7436fce7663f224cc8",
            ["model-00005-of-00065.safetensors"] = "530ca20b1099d4cf86ddd41cf80827db69fd0159f9d648e7d0c707a0c6766520",
            ["model-00006-of-00065.safetensors"] = "884009679f35c6e32bd9a270ca1309cfdb77c2154e0ed5ee69d64b768dd2aab2",
            ["model-00007-of-00065.safetensors"] = "3f28c4c1b8cd4e6cc557041912e611a67f3221bd6846681bc6c8fd4050c5a550",
            ["model-00008-of-00065.safetensors"] = "34a877b8732fb40c387c85281f9124b3accfefcc6c5dfc06236cb76748f9da64",
            ["model-00009-of-00065.safetensors"] = "530fe45931c1ea5ea3e92bac897cb1a68ec4542257832da4caf96e815aa653d1",
            ["model-00010-of-00065.safetensors"] = "ebc1f040319ccbc09c80da8c616f31457338eeb9b01ad668aeb6ce573eb55619",
            ["model-00011-of-00065.safetensors"] = "3b453c1c891bc317db4754d0dc854ead5d6b7cc7592fdcf28a701ff1c456905a",
            ["model-00012-of-00065.safetensors"] = "bca39fdae5e631d66727ce165149117436844c145518f8a649ab144d8b9f7cb6",
            ["model-00013-of-00065.safetensors"] = "e9bfaa7616b42801e1292c4e23a39ab6e57a2c81486e084bdf8c414ec4e7af8d",
            ["model-00014-of-00065.safetensors"] = "24d5f3c4f3d7baa1ef45384602aebb733596faa382fb228a6d52a9b88a4634b1",
            ["model-00015-of-00065.safetensors"] = "66963a310cce4e35f603ca9714c5491d86f85ae02a09f56668c536cf2a244fd6",
            ["model-00016-of-00065.safetensors"] = "52da5170ac0a65525af70f34467cc8beada9d453c95bb243e19f80b5ee97e516",
            ["model-00017-of-00065.safetensors"] = "1f32c65f53e64caf0ca59c09ed8234f8f41636c2f5485b746d3b34dcd9c67503",
            ["model-00018-of-00065.safetensors"] = "eb04394a8832b5f2a709de033a5806bc67e102a2f268e561a4ababf8e8377ab5",
            ["model-00019-of-00065.safetensors"] = "fe5a5578ffce9a7e6cb7731f5265b06f9c8e7b02ee56c4e57fdf3252b291f863",
            ["model-00020-of-00065.safetensors"] = "408f302d47a111bb030e3fb5e1a96f8924934022e7fd1e329733573eacd80be9",
            ["model-00021-of-00065.safetensors"] = "e284e8fe96313fb5331e18143ff94c4f87b2fbcdd81deda82fe67bd52b8b709c",
            ["model-00022-of-00065.safetensors"] = "61af8691291bf433212772d87b832ed9c3fea2010d069d90490d2c3f1fc22ce4",
            ["model-00023-of-00065.safetensors"] = "809539e8af99974e65245b94932d353bd81d096776bda380e3d0a7cec64a9c47",
            ["model-00024-of-00065.safetensors"] = "37c0649323b65e0b8b64aa730033b6f98d287e88bfefb6cbb0028a07d9a566b4",
            ["model-00025-of-00065.safetensors"] = "1b5199d9970783c36ced4161f57a30b1421b40ad743e80accf15538b293fc3c6",
            ["model-00026-of-00065.safetensors"] = "efcf25245a7219b2127afd9aa87b67a58b2029bad556a13c49780916e5e82f3a",
            ["model-00027-of-00065.safetensors"] = "5abe5dacb780c907a23bcb8f6fbd1ede53c24541e2a0992e6b7b19713da921ff",
            ["model-00028-of-00065.safetensors"] = "873eb51770212e1762324100c520af241c5aefdb89f9bd6f4000d452f0295f3f",
            ["model-00029-of-00065.safetensors"] = "b4c492e1bc6d728b76ed33061b869b7814a05ae046c45bdc7ce53971d0f4f445",
            ["model-00030-of-00065.safetensors"] = "2a236ac9aea636f89900c8e607a29d69e48bb564ccde77d9ad20beea1c357f28",
            ["model-00031-of-00065.safetensors"] = "aeb9dd24bf94aa67cc4e2492b219cffbdc0e7031f3caada5afae6b6e833b1931",
            ["model-00032-of-00065.safetensors"] = "c096494190bc5d1a6a7bffff4e451ff3b84b104976ba78957cc27ac72f99face",
            ["model-00033-of-00065.safetensors"] = "9cea858f7d420d1d929060c774a3f98e542c62ad9228ff5fce43e121693641a4",
            ["model-00034-of-00065.safetensors"] = "5fe5396b018e21f4f4432a95ed4da1268ae6f3a1a34751d9fa97afafe10773da",
            ["model-00035-of-00065.safetensors"] = "03c4ee5dcf4cc9f7367ef75b4036fa06c2f22db929e6f8758847d0e9442a49f5",
            ["model-00036-of-00065.safetensors"] = "566340dcd83bb3f4df7442cd44652f4933aaa93b20b6b101b990ee14fe715a54",
            ["model-00037-of-00065.safetensors"] = "90d570c8f48ad3c1bd1de8d3a9a8586008ee091749dd02424a8ba09166e4719d",
            ["model-00038-of-00065.safetensors"] = "742767a13d4571d9b91c477c91f5ca7dcdc156ab134e7ee4c26bfa512fa4802f",
            ["model-00039-of-00065.safetensors"] = "f1791fd0124f00b946c12cd95bb870a8c8802394dcbfaab94ca532eeb38cc26e",
            ["model-00040-of-00065.safetensors"] = "a7b9983b56fdc96e87c33a5f94d9271be77a597ef2791cb7449a064ff51ff2dc",
            ["model-00041-of-00065.safetensors"] = "67f3cf91b1e5bfb7ff98b342dd6d1c228ed14083551c3cbda64950e1c873aeee",
            ["model-00042-of-00065.safetensors"] = "fe77807a3fc0f14551d7ed61def1c8f82ffe6ae5695601ef78965052b63f885e",
            ["model-00043-of-00065.safetensors"] = "5e055cbf9fb52dd7c82d64e62d2849d73bb33c539396231f5a2dc876331ccf32",
            ["model-00044-of-00065.safetensors"] = "5cbe51ecdec20388a8e060406159ae936b5048e24c78db272418621a3602da9c",
            ["model-00045-of-00065.safetensors"] = "ac1d8a0ef71057b54b37876cf8613ccfd762080a0c45875b7b8ad19308ab5b8f",
            ["model-00046-of-00065.safetensors"] = "d20deb8735a95faccd8e755e3508d9fc5cdbf56e68747f627c932fe7d33cff68",
            ["model-00047-of-00065.safetensors"] = "4224f8422503fa97240fb4807e5385d9216f4db9036ead21316b037ebc7d5374",
            ["model-00048-of-00065.safetensors"] = "673c83439c37bc5ecf71aa38bcfd613cb0ed26277a9196d6108b18eb53af145d",
            ["model-00049-of-00065.safetensors"] = "a3bf7351528542cb7644084e84a0f1fa40a4771a24791e867dacce71d4af4071",
            ["model-00050-of-00065.safetensors"] = "b826f80b7337533f7799c6e1542fe371458339ec2d7fd9813f80dcce976a7441",
            ["model-00051-of-00065.safetensors"] = "884eefee5351ca0a52de217f26f2b7f5b2484d6957a4b74f389dba43fe4584f6",
            ["model-00052-of-00065.safetensors"] = "6d20c9fafd55a2a9e25acd6f30ed92ed1b730e566d9693e55b2638fdc5deb2ed",
            ["model-00053-of-00065.safetensors"] = "713a151e6083ac56f3661d9b10d9acc8b5d2ce43aec3d72b3631042f238e7046",
            ["model-00054-of-00065.safetensors"] = "cc5791325daf99301bb294915a7d81c869ce9d17c53622373dce488e35e400b8",
            ["model-00055-of-00065.safetensors"] = "6c887786daac81531eb60728aa0d27b923b174788c684186bb1452eaaec57833",
            ["model-00056-of-00065.safetensors"] = "d659287b823fe1d40a60ec8df5440d69ab25878d6a7e7353a2beb61900eb2e78",
            ["model-00057-of-00065.safetensors"] = "9bbea409c158af2fe91e434c9513c5774d4aed7abf2780483b78b6eb82e6abc9",
            ["model-00058-of-00065.safetensors"] = "95699cdf416721fbd5c87ef632689f2643b9621730176e71bd7a1f43285ddfa2",
            ["model-00059-of-00065.safetensors"] = "e01906958b470277d0755362f99889f1e33086a52013e7d935541b57244b44ab",
            ["model-00060-of-00065.safetensors"] = "ff4bef8e7d3d2e9242ec21d88c59543ccd6f34c64614fb2c98fb56042160492e",
            ["model-00061-of-00065.safetensors"] = "69bfe7f8820dbfbdf1f38f3b4d09417cd636c54daec075b7bb3a23249488e60f",
            ["model-00062-of-00065.safetensors"] = "162fd8551e55c282caa96561c22bdbafb9a876879332bf7926ee1026765ae28d",
            ["model-00063-of-00065.safetensors"] = "4d598f644de453cb9aa17b39fde3c79aa70a5c90f0393e9257c93dbb4e4b790d",
            ["model-00064-of-00065.safetensors"] = "3186332d3f9a693f0d902f1ddd7202bf684c506575d528c8eda6e43f5acd1b5e",
            ["model-00065-of-00065.safetensors"] = "8d64517fa56e8c8aa8f18029cf13059539bba4238148f74540c735c4c4dead7d",
            ["tokenizer.json"] = "c93b11a3d64e1cd925d2264178fce1741f31bf44d20ee1f2259ea2bdd01f8282",
            ["config.json"] = "898f80bc1fd903ea427308eba3c1f0a67bc30f6e58cf31455ccbdf76ec9538f5",
            ["generation_config.json"] = "7d7096774bbf2ee16b5b4ed86703a2a5baa982dd18e7301eca438123da2ffe36",
            ["tokenizer_config.json"] = "de4a4da1aa15630d853359abaae977b0dc5c1566b97b0925eacdc03942e2b627",
            ["chat_template.jinja"] = "e97f1384e4a5379843a16a329a5eb049e1ee51d4018525bd96685cfe389e871a",
            ["model.safetensors.index.json"] = "0765a4df079ca7441a5663f8a9e3949aa51041e1d5f063ae6da95a5d73a500ba",
            ["LICENSE.md"] = "8d5d4e7df1df6709a71c014875ea1b773ca4f896ac485f1c82ea2a26f7354fb9",
                    },
                },
                Notes = "65 safetensors shards, 626,061,868,552 bytes (the hub's per-file sizes at the pinned revision; docs/Research/ERGO_ARCHITECTURE.md). Hosting needs the layer-split "
                    + "planner's fit check to pass, which on 80 GB cards means more than eight of them. Not supported in this release and named so: Amazon-FMR/Ergo-bf16 (2.2 TB, read for tiny fixtures only), "
                    + "Amazon-FMR/Ergo-mxfp8 and Amazon-FMR/Ergo-dspark (the speculative-decoding draft); no speculative-decoding throughput is claimed for the base model. "
                    + "License 'Amazon Ergo Open-Weights License' (LICENSE.md): use, modification, redistribution and commercial use are free, subject to its Acceptable Use Policy (Exhibit A: prohibited uses, "
                    + "responsible-AI requirements, guardrails and risk disclosure, no EU-AI-Act high-risk use); a model-as-a-service business, where third parties direct inputs and receive outputs through an API or "
                    + "hosted endpoint, with group revenue above US$20M in 12 months needs a separate written agreement with Amazon first; internal use, research and use inside the licensee's own non-MaaS product are excluded.",
            },
        ],
    };
}
