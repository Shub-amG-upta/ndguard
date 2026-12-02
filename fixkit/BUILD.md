# ndguard fix kit: how to build it

One patch on llama.cpp **b11371** (`99b95488cac0f00ce3f05af113a8c1e287753f87`). It adds one environment variable to the Hexagon backend:

- `ND_HMX_NHVX=<k>` caps the HVX threads of the **HMX matrix multiplies only** at k. `ND_HMX_NHVX=1` is the fix. Unset (or 0) = stock b11371.
- At the first HMX matmul the server prints, on stderr:
  `nd hmxcap: HMX matmuls use K HVX threads (session S, ND_HMX_NHVX=V, ND_HMX_MATCH=(all))`
  (ndguard's `verify.py` parses it; no line = a build without the fix).

Nothing else changes: no other switch, no other file. The patch is `0001-ndguard-fix-kit.patch` (1 file, +7 / −1).

## Build (Linux or macOS with Docker; about 20 min, 8 GB RAM is enough with `-j 8`)

```sh
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout 99b95488cac0f00ce3f05af113a8c1e287753f87
git apply --check /path/to/0001-ndguard-fix-kit.patch
git apply /path/to/0001-ndguard-fix-kit.patch          # or: git am, to keep the commit

docker run --rm --platform linux/amd64 -u $(id -u):$(id -g) --volume "$PWD":/workspace \
  -e HF_UI_VERSION=b11371 \
  ghcr.io/snapdragon-toolchain/arm64-android@sha256:c012b8174f4154088ee027077e9cb80e68cc9a494d46f63454a050fa4789897b \
  bash -lc '
    set -e; cd /workspace
    cp docs/backend/snapdragon/CMakeUserPresets.json .
    cmake --preset arm64-android-snapdragon-release -B build-snapdragon -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=OFF
    cmake --build build-snapdragon -j 8
    cmake --install build-snapdragon --prefix pkg/llama.cpp'
```

The image is `ghcr.io/snapdragon-toolchain/arm64-android:v0.7`, pinned by digest. `HF_UI_VERSION=b11371` makes the server's web-UI download
use the b11371 assets (a commit above a tag can name a build number with no published UI).

## Check the package

```sh
cd pkg/llama.cpp
{ find ./lib -type f; echo ./bin/llama-server; } | sort | xargs shasum -a 256 > ../../MANIFEST.check
diff ../../MANIFEST.check /path/to/MANIFEST.sha256 && echo "package equal to the fix kit's"
strings lib/libggml-hexagon.so | grep 'nd hmxcap'                       # the line above, with %d
```

`MANIFEST.sha256` in this folder lists exactly those files (`./lib` and `./bin/llama-server`), the set the board drivers push and check.
Byte-identical results need the same image digest and preset.

## Run it on a Snapdragon board or phone

Push `pkg/llama.cpp/bin/llama-server` and `pkg/llama.cpp/lib/` to the device, then start the server with
`LD_LIBRARY_PATH=<lib> ADSP_LIBRARY_PATH=<lib>` (both are needed, or the backend silently falls back to the CPU) and
`ND_HMX_NHVX=1` in the environment, e.g.

```sh
cd /data/local/tmp/llm/fixkit && LD_LIBRARY_PATH=$PWD/lib ADSP_LIBRARY_PATH=$PWD/lib ND_HMX_NHVX=1 \
  ./bin/llama-server -m <model.gguf> --device HTP0 -ngl 99 -c 4096 -np 1
```

and look for the `nd hmxcap` line in its log. `ndguard` (this repository, `tools/ndguard`) can verify the line and switch the variable for you.
