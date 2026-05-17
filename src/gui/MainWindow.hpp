// =============================================================================
// MainWindow.hpp — SpectralTransfer main window.
//
// Three spectrograms: Source | Target | Result
// Mix slider: 0.0 (source unchanged) to 1.0 (full transfer)
//
// Real-time update system — single worker thread with latest-value semantics:
//   Main thread  : stores mix value in atomic, signals worker, returns immediately
//   Worker thread: wakes up, reads latest mix, computes apply(), posts result
//   If slider moves again while worker is computing, worker picks up the new
//   value on the next iteration — old intermediate values are discarded.
//
// Playback system with pause/resume:
//   PLAY button  — starts or resumes playback
//   STOP button  — pauses at current position
//   RESET button — clears all loaded files and resets state
// =============================================================================

#pragma once

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stop_token>
#include <thread>

#include <QMainWindow>
#include <QLabel>
#include <QPushButton>
#include <QSlider>
#include <QHBoxLayout>
#include <QVBoxLayout>

#include "audio/AudioBuffer.hpp"
#include "audio/SpectralTransfer.hpp"
#include "audio/StftProcessor.hpp"
#include "gui/SpectrogramWidget.hpp"

namespace st {

enum class PlaybackState { Stopped, Playing, Paused };

class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    explicit MainWindow(QWidget* parent = nullptr);
    ~MainWindow() override;

private slots:
    void onLoadSource();
    void onLoadTarget();
    void onPlaySource();
    void onPlayResult();
    void onStopPlayback();
    void onSaveResult();
    void onReset();
    void onMixChanged(int value);
    void onMixDebounced();

private:
    void setupUi();
    void setupMenuBar();
    void updateMixLabel();
    void updateResult();
    void updatePlaybackButtons();
    void setControlsEnabled(bool enabled);

    // -------------------------------------------------------------------------
    // Worker thread — real-time spectral transfer computation
    // -------------------------------------------------------------------------
    void startWorker();
    void stopWorker();
    void requestUpdate(float mix);  // called from main thread on slider change
    void workerLoop(std::stop_token stop_token);

    // -------------------------------------------------------------------------
    // Playback thread
    // -------------------------------------------------------------------------
    void stopPlayback();
    void startPlayback(const float*  samples,
                       std::size_t   n_samples,
                       std::uint32_t sample_rate,
                       bool          is_result);
    void playBufferOnThread(const float*    samples,
                            std::size_t     n_samples,
                            std::uint32_t   sample_rate,
                            std::stop_token stop_token);

    void loadFile(const QString& path, bool is_source);

    // -------------------------------------------------------------------------
    // Widgets
    // -------------------------------------------------------------------------
    eq::SpectrogramWidget* source_widget_  = nullptr;
    eq::SpectrogramWidget* target_widget_  = nullptr;
    eq::SpectrogramWidget* result_widget_  = nullptr;

    QSlider*     mix_slider_       = nullptr;
    QLabel*      mix_label_        = nullptr;
    QLabel*      info_label_       = nullptr;
    QWidget*     mix_panel_        = nullptr;

    QPushButton* load_src_button_  = nullptr;
    QPushButton* load_tgt_button_  = nullptr;
    QPushButton* play_src_button_  = nullptr;
    QPushButton* play_res_button_  = nullptr;
    QPushButton* stop_button_      = nullptr;
    QPushButton* save_button_      = nullptr;
    QPushButton* reset_button_     = nullptr;

    // -------------------------------------------------------------------------
    // Audio pipeline
    // -------------------------------------------------------------------------
    eq::StftConfig                     config_;
    std::unique_ptr<eq::StftProcessor> processor_;
    SpectralTransfer                   transfer_;

    // source_matrix_ is read by the worker thread and written by the main
    // thread (on file load). Protected by source_mutex_ (shared_mutex):
    //   worker holds shared (read) lock during apply()
    //   main thread holds unique (write) lock when assigning source_matrix_
    std::unique_ptr<eq::AudioBuffer>   source_buffer_;
    std::unique_ptr<eq::AudioBuffer>   target_buffer_;
    std::unique_ptr<eq::StftMatrix>    source_matrix_;
    std::unique_ptr<eq::StftMatrix>    target_matrix_;
    std::unique_ptr<eq::StftMatrix>    result_matrix_;
    mutable std::shared_mutex          source_mutex_;

    // Reconstructed result buffer — cached to support pause/resume
    std::shared_ptr<std::vector<float>> current_play_buffer_;
    std::uint32_t                       current_play_sr_ = 48000;
    bool                                playing_result_  = false;

    QString source_file_path_;
    QString target_file_path_;

    // -------------------------------------------------------------------------
    // Worker thread — latest-value semantics
    // -------------------------------------------------------------------------
    std::jthread            worker_thread_;
    std::mutex              worker_mutex_;       // guards condition variable
    std::condition_variable worker_cv_;          // wakes worker when new request
    std::atomic<float>      pending_mix_{ 0.0f };// latest requested mix value
    std::atomic<bool>       new_request_{ false };// true = worker has work to do
    std::atomic<bool>       worker_ready_{ false };// true = files loaded

    // -------------------------------------------------------------------------
    // Playback thread
    // -------------------------------------------------------------------------
    std::jthread              playback_thread_;
    std::atomic<bool>         stop_playback_flag_{ false };
    std::atomic<std::size_t>  playback_position_{ 0 };
    PlaybackState             playback_state_{ PlaybackState::Stopped };
};

} // namespace st