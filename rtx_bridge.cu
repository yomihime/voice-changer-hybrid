// Driver-only TensorRT-RTX bridge. Compile offline with nvcc -ptx -arch=compute_80 --fmad=false.
// Expand adjacent HuBERT frames at the half-hop and generate decoder pitch
// controls without copying the feature matrix back to the host.
extern "C" __global__ void bridge(const float *src, float *dst, const float *raw,
                                  const float *hist, const double *ctrl,
                                  float *pitchf, long long *pitch,
                                  int full, int n, int count, int width, int mode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * 768) {
        int frame = (full - n) / 2 - 1 + (i / 768 + 1) / 2;
        dst[i] = src[frame * 768 + i % 768];
    }
    if (i >= n) return;
    int frame = full - n - 3 + i;
    int j = frame - (full - count);
    float f = hist[frame];
    if (j >= 0 && (mode != 1 || j >= 3)) {
        float r = raw[j];
        bool close = mode == 2 && j < width && f > 0 && r > 0 && fabsf(r - f) < r * .08f;
        f = close ? f * .6f + r * .4f : r;
    }
    f *= (float)ctrl[1];
    pitchf[i] = f;
    double bin = 1. + ((double)log1pf(f / 700.f) - ctrl[2]) * ctrl[3];
    pitch[i] = __double2ll_rn(fmin(255., fmax(1., bin)));
}

// A separate launch supplies the inter-block ordering needed for phase.
extern "C" __global__ void align_phase(const float *hz, const double *ctrl, float *phase, int anchor) {
    double sum = 0.;
    for (int i = 0; i < anchor; ++i) sum += hz[i];
    double p = ctrl[0] - sum / 100.;
    phase[0] = (float)((p - floor(p)) * 6.283185307179586);
}

// Per-plane updates are packed in L12, projection, K0, V0, ... order.
// Each thread owns one column and a row class modulo the 10-frame hop.
// Old values are consumed before overwriting them, with no inter-block races.
extern "C" __global__ void refresh_history(unsigned short *history, const unsigned short *delta,
                                          int frames, int wide, int depth, int narrow) {
    const int plane = blockIdx.y;
    const int span = 1 + 2 * depth;
    const int width = plane > 0 && plane <= span ? wide : narrow;
    const int prefix = plane * narrow + (plane ? min(plane - 1, span) : 0) * (wide - narrow);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    history += plane * frames * 768 + tid % 768;
    delta += prefix * 768 + tid % 768;
    int row = tid / 768;
    for (; row < frames - width; row += 10)
        history[row * 768] = history[(row + 10) * 768];
    for (; row < frames; row += 10)
        history[row * 768] = delta[(row - frames + width) * 768];
}
