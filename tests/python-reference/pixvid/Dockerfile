# The PixVid reference environment: hartsy-ref:cpu (torch 2.7.1 CPU, transformers 5.25.1) plus ftfy, which upstream's prompt cleaning imports.
# The upstream checkout (Roblox/PixVid 478cfe80) and the weights are mounted read-only at run time; run with --network none and PIXVID_KERNELS=0.
FROM hartsy-ref:cpu
RUN printf '%s\n' \
    'ftfy==6.3.1 --hash=sha256:7c70eb532015cd2f9adb53f101fb6c7945988d023a085d127d1573dc49dd0083' \
    'wcwidth==0.9.6 --hash=sha256:a1e564ff7fc57c735e8d798048c2be7ccad6f6e8caa5e2e44979ec56b98aa85c' > /tmp/pixvid.txt \
    && pip install --no-cache-dir --only-binary :all: --require-hashes --no-deps --platform any --target /usr/local/pixvid-deps -r /tmp/pixvid.txt
ENV PYTHONPATH=/usr/local/pixvid-deps PIXVID_KERNELS=0
