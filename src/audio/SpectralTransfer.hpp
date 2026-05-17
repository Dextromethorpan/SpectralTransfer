// =============================================================================
// SpectralTransfer.hpp — Imposes the spectral envelope of a target recording
//                         onto a source recording in the STFT domain.
//
// What spectral transfer does
// ---------------------------
// It takes the spectral SHAPE (energy distribution across frequencies) from
// a target recording and imposes it onto a source recording. The content of
// the source is preserved — the words, the melody, the rhythm — but the
// timbral character changes to match the target.
//
// Example:
//   Source : a dry piano recording
//   Target : a forest ambience recording
//   Result : the piano notes with the spectral colouration of the forest
//
// Algorithm per frame
// -------------------
// 1. Compute the spectral envelope of the source frame (smooth magnitude)
// 2. Compute the spectral envelope of the target (averaged across all frames)
// 3. Divide source frame by its own envelope  → whitened (flat spectrum)
// 4. Multiply by target envelope              → imposed new spectral shape
// 5. Blend with original using mix parameter  → 0.0=source, 1.0=full transfer
//
// The envelope is computed using a simple moving average across frequency bins
// (cepstral smoothing would be more accurate but this is educational).
//
// Design decisions
// ----------------
// - Target envelope is computed once from the entire target matrix and cached.
//   This avoids recomputing it on every apply() call.
// - The mix parameter allows partial transfer — useful for subtle timbral
//   colouration rather than full replacement.
// - Phase is never modified — only magnitude envelopes are touched.
// =============================================================================

#pragma once

#include <string>
#include <vector>
#include "StftProcessor.hpp"

namespace st {

class SpectralTransfer {
public:
    // Mix range: 0.0 = source unchanged, 1.0 = full spectral transfer
    static constexpr float MIN_MIX  = 0.0f;
    static constexpr float MAX_MIX  = 1.0f;

    // Smoothing window size in bins for envelope estimation.
    // Larger = smoother envelope, less detail transferred.
    static constexpr std::size_t SMOOTH_BINS = 20;

    SpectralTransfer() = default;

    // -------------------------------------------------------------------------
    // Learn the target spectral envelope from a matrix.
    // Must be called before apply().
    // The envelope is the average magnitude per bin across all frames,
    // smoothed with a moving average.
    // -------------------------------------------------------------------------
    void learn(const eq::StftMatrix& target_matrix);

    // -------------------------------------------------------------------------
    // Apply spectral transfer to the source matrix.
    // Returns a new matrix — source is not modified.
    //
    // mix = 0.0  → source unchanged
    // mix = 0.5  → blend of source and transferred spectrum
    // mix = 1.0  → full spectral transfer
    // -------------------------------------------------------------------------
    [[nodiscard]] eq::StftMatrix apply(
        const eq::StftMatrix& source_matrix,
        float                 mix) const;

    // -------------------------------------------------------------------------
    // True if learn() has been called with a valid matrix.
    // -------------------------------------------------------------------------
    [[nodiscard]] bool has_target() const noexcept {
        return !target_envelope_.empty();
    }

    // -------------------------------------------------------------------------
    // The learned target envelope (magnitude per bin).
    // -------------------------------------------------------------------------
    [[nodiscard]] const std::vector<float>& target_envelope() const noexcept {
        return target_envelope_;
    }

    [[nodiscard]] std::string describe(float mix) const;

private:
    // Compute smoothed envelope from a raw magnitude-per-bin vector.
    [[nodiscard]] static std::vector<float>
    smooth(const std::vector<float>& envelope,
           std::size_t               window) noexcept;

    std::vector<float> target_envelope_; // smoothed, one value per bin
};

} // namespace st