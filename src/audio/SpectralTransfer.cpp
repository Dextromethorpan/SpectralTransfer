// =============================================================================
// SpectralTransfer.cpp — Spectral envelope transfer implementation.
// =============================================================================

#include "SpectralTransfer.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>

namespace st {

// =============================================================================
// learn — compute and cache target spectral envelope
// =============================================================================

void SpectralTransfer::learn(const eq::StftMatrix& target_matrix)
{
    const std::size_t n_bins   = target_matrix.n_bins();
    const std::size_t n_frames = target_matrix.n_frames();

    if (n_bins == 0 || n_frames == 0) return;

    // Compute mean magnitude per bin across all frames.
    std::vector<float> raw_envelope(n_bins, 0.0f);
    for (std::size_t bin = 0; bin < n_bins; ++bin) {
        float sum = 0.0f;
        for (std::size_t frame = 0; frame < n_frames; ++frame) {
            sum += std::abs(target_matrix(bin, frame));
        }
        raw_envelope[bin] = sum / static_cast<float>(n_frames);
    }

    // Smooth the envelope to get spectral shape, not fine detail.
    target_envelope_ = smooth(raw_envelope, SMOOTH_BINS);
}

// =============================================================================
// apply — impose target envelope onto source
// =============================================================================

eq::StftMatrix SpectralTransfer::apply(
    const eq::StftMatrix& source_matrix,
    float                 mix) const
{
    mix = std::clamp(mix, MIN_MIX, MAX_MIX);

    eq::StftMatrix result = source_matrix;

    if (!has_target() || mix == 0.0f) return result;

    const std::size_t n_bins   = source_matrix.n_bins();
    const std::size_t n_frames = source_matrix.n_frames();

    // Clamp target envelope to the source bin count in case they differ.
    const std::size_t env_bins = std::min(n_bins, target_envelope_.size());

    for (std::size_t frame = 0; frame < n_frames; ++frame) {

        // 1. Compute source envelope for this frame (smoothed magnitude).
        std::vector<float> src_env(n_bins, 0.0f);
        for (std::size_t bin = 0; bin < n_bins; ++bin) {
            src_env[bin] = std::abs(source_matrix(bin, frame));
        }
        src_env = smooth(src_env, SMOOTH_BINS);

        // 2. Apply transfer per bin.
        for (std::size_t bin = 0; bin < env_bins; ++bin) {
            const float src_mag = src_env[bin];
            const float tgt_mag = target_envelope_[bin];

            // Ratio: how much to scale this bin.
            // If source envelope is near zero, leave the bin unchanged.
            if (src_mag < 1e-8f) continue;

            const float ratio = tgt_mag / src_mag;

            // Blend between original (ratio=1) and transferred (ratio).
            const float blended_ratio = 1.0f + mix * (ratio - 1.0f);

            // Apply to the complex cell — scales magnitude, preserves phase.
            result(bin, frame) *= std::complex<float>(blended_ratio, 0.0f);
        }
    }

    return result;
}

// =============================================================================
// smooth — moving average across frequency bins
// =============================================================================

std::vector<float> SpectralTransfer::smooth(
    const std::vector<float>& envelope,
    std::size_t               window) noexcept
{
    if (envelope.empty() || window == 0) return envelope;

    const std::size_t n = envelope.size();
    std::vector<float> result(n, 0.0f);
    const std::size_t half = window / 2;

    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t lo = (i >= half) ? i - half : 0;
        const std::size_t hi = std::min(i + half + 1, n);
        float sum = 0.0f;
        for (std::size_t j = lo; j < hi; ++j) sum += envelope[j];
        result[i] = sum / static_cast<float>(hi - lo);
    }

    return result;
}

std::string SpectralTransfer::describe(float mix) const
{
    if (!has_target()) {
        return "SpectralTransfer: no target loaded";
    }
    const float max_env = *std::max_element(
        target_envelope_.begin(), target_envelope_.end());
    return std::format(
        "SpectralTransfer(bins={}, mix={:.2f}, "
        "target_peak_envelope={:.4f})",
        target_envelope_.size(), mix, max_env);
}

} // namespace st