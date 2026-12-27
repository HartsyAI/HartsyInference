#!/usr/bin/env python3
"""Test clean direct and transitive NuGet consumers on both supported frameworks."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as xml

from ptx import require, verify


def check(root, version, stage, feed, sources):
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        cache = work / "packages"
        project = work / "consumer.csproj"
        project.write_text(f"""<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFrameworks>net8.0;net10.0</TargetFrameworks>
    <OutputType>Exe</OutputType>
  </PropertyGroup>
  <ItemGroup>
    <PackageReference Include="{root}" Version="[{version}]" />
  </ItemGroup>
</Project>
""", encoding="utf-8")
        (work / "Program.cs").write_text('System.Console.WriteLine("PTX consumer");\n', encoding="utf-8")

        def dotnet(*args):
            subprocess.run(["dotnet", *args], cwd=work, env=dict(os.environ, NUGET_PACKAGES=str(cache)), check=True)

        # Even an empty global cache can pick an older build of the same version from another feed.
        config = xml.Element("configuration")
        feeds = xml.SubElement(config, "packageSources")
        mapping = xml.SubElement(config, "packageSourceMapping")
        for index, source in enumerate([feed, *sources]):
            key = f"feed{index}"
            xml.SubElement(feeds, "add", key=key, value=str(source))
            group = xml.SubElement(mapping, "packageSource", key=key)
            for pattern in ("HartsyInference", "HartsyInference.*") if index == 0 else ("*",):
                xml.SubElement(group, "package", pattern=pattern)
        xml.ElementTree(config).write(work / "NuGet.Config", encoding="utf-8")
        dotnet("restore", "--configfile", "NuGet.Config", "--no-cache", "--force-evaluate")
        for package in {root, "HartsyInference.Cuda"}:
            filename = f"{package}.{version}.nupkg"
            restored = cache / package.lower() / version.lower() / filename.lower()
            require(restored.read_bytes() == (feed / filename).read_bytes(), f"Wrong package restored: {filename}")
        for framework in ("net8.0", "net10.0"):
            print(f"Checking {root} consumer on {framework}", flush=True)
            dotnet("build", "-c", "Release", "-f", framework, "--no-restore")
            output = work / "bin" / "Release" / framework
            verify(stage, output / "Ptx")
            dotnet("publish", "-c", "Release", "-f", framework, "--no-build", "--no-restore")
            verify(stage, output / "publish" / "Ptx")

            # An upgrade can leave files newer than the replacement package in both output trees.
            for directory in (output, output / "publish"):
                stale = next((directory / "Ptx").glob("*.ptx"))
                when = stale.stat().st_mtime + 86400
                stale.write_bytes(b"old module")
                os.utime(stale, (when, when))
            dotnet("build", "-c", "Release", "-f", framework, "--no-restore")
            verify(stage, output / "Ptx")
            dotnet("publish", "-c", "Release", "-f", framework, "--no-build", "--no-restore")
            verify(stage, output / "publish" / "Ptx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("feed", type=Path)
    parser.add_argument("version")
    parser.add_argument("--source", action="append", default=[], help="Additional dependency feed")
    args = parser.parse_args()
    verify(args.stage, args.feed / f"HartsyInference.Cuda.{args.version}.nupkg")
    for name in ("HartsyInference.Cuda", "HartsyInference.Engine", "HartsyInference"):
        check(name, args.version, args.stage, args.feed.resolve(), args.source)
