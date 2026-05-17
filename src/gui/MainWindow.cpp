// =============================================================================
// MainWindow.cpp — SpectralTransfer main window implementation.
// =============================================================================

#define NOMINMAX
#include <windows.h>

#include "MainWindow.hpp"

#include <cmath>
#include <QDebug>
#include <QFileDialog>
#include <QFileInfo>
#include <QMenuBar>
#include <QMessageBox>
#include <QStatusBar>

#include <portaudio.h>
#include <sndfile.h>

namespace st {

static constexpr int MIX_MIN     =    0;
static constexpr int MIX_MAX     = 1000;  // 0.000 to 1.000 in steps of 0.001
static constexpr int MIX_DEFAULT =  800;  // 0.800

// =============================================================================
// Construction
// =============================================================================

MainWindow::MainWindow(QWidget* parent)
    : QMainWindow(parent)
    , config_{ .sample_rate = 48'000 }
{
    setWindowTitle("Spectral Transfer");
    setMinimumSize(1300, 700);

    setStyleSheet(R"(
        QMainWindow, QWidget {
            background-color: #090e12;
            color: #6ab4c8;
            font-family: 'Segoe UI';
            font-size: 12px;
            letter-spacing: 1px;
        }
        QPushButton {
            background-color: #060c10;
            color: #6ab4c8;
            border: 1px solid #1a2a35;
            border-radius: 0px;
            padding: 8px 14px;
            min-width: 90px;
            letter-spacing: 2px;
            font-size: 10px;
        }
        QPushButton:hover    { background-color: #0d1e28; border-color: #6ab4c8; }
        QPushButton:pressed  { background-color: #6ab4c8; color: #090e12; }
        QPushButton:disabled { color: #1a2a35; border-color: #0d1820; }
        QPushButton#stopBtn  { border-color: #6ab4c8; color: #6ab4c8; }
        QPushButton#stopBtn:hover { border-color: #9ad4e8; color: #9ad4e8; }
        QSlider::groove:horizontal { height: 2px; background: #0d1e28; }
        QSlider::handle:horizontal {
            background: #090e12;
            border: 1px solid #6ab4c8;
            width: 12px; height: 12px;
            margin: -5px 0; border-radius: 6px;
        }
        QSlider::sub-page:horizontal { background: #6ab4c8; }
        QLabel { color: #6ab4c8; }
        QMenuBar {
            background-color: #060c10;
            color: #6ab4c8;
            border-bottom: 1px solid #1a2a35;
        }
        QMenuBar::item:selected { background-color: #0d1e28; }
        QMenu { background-color: #060c10; border: 1px solid #1a2a35; color: #6ab4c8; }
        QMenu::item:selected { background-color: #0d1e28; }
        QStatusBar { background-color: #060c10; color: #2a4a5a; border-top: 1px solid #1a2a35; font-size: 10px; }
    )");

    setupUi();
    setupMenuBar();
    setControlsEnabled(false);
    startWorker();
}

MainWindow::~MainWindow()
{
    stopWorker();
    stopPlayback();
}

// =============================================================================
// Worker thread — real-time spectral transfer with latest-value semantics
// =============================================================================

void MainWindow::startWorker()
{
    worker_thread_ = std::jthread([this](std::stop_token st) {
        workerLoop(st);
    });
}

void MainWindow::stopWorker()
{
    if (worker_thread_.joinable()) {
        worker_thread_.request_stop();
        worker_cv_.notify_all();  // wake the worker so it can check stop token
        worker_thread_.join();
    }
}

void MainWindow::requestUpdate(float mix)
{
    // Store the latest value and signal the worker.
    // This is called from the main thread on every slider tick.
    // The worker will pick up whatever the latest value is when it wakes.
    pending_mix_.store(mix, std::memory_order_relaxed);
    new_request_.store(true,  std::memory_order_release);
    worker_cv_.notify_one();
}

void MainWindow::workerLoop(std::stop_token stop_token)
{
    while (!stop_token.stop_requested()) {

        // Wait until a new request arrives or stop is requested.
        {
            std::unique_lock<std::mutex> lock(worker_mutex_);
            worker_cv_.wait(lock, [&] {
                return new_request_.load(std::memory_order_acquire)
                    || stop_token.stop_requested();
            });
        }

        if (stop_token.stop_requested()) break;

        // Consume the request — clear the flag BEFORE reading the value.
        // If a new request arrives while we compute, we'll catch it next iteration.
        new_request_.store(false, std::memory_order_release);

        if (!worker_ready_.load()) continue;

        const float mix = pending_mix_.load(std::memory_order_relaxed);

        // Read source_matrix_ under a shared lock.
        // Main thread holds a unique lock when writing source_matrix_.
        std::unique_ptr<eq::StftMatrix> src_copy{ nullptr };
        SpectralTransfer transfer_copy;
        eq::StftConfig   config_copy{};
        {
            std::shared_lock<std::shared_mutex> lock(source_mutex_);
            if (!source_matrix_) continue;
            // Copy what we need so we release the lock before the heavy computation.
            src_copy      = std::make_unique<eq::StftMatrix>(*source_matrix_);
            transfer_copy = transfer_;
            config_copy   = config_;
        }

        // Heavy computation — runs without any lock held.
        eq::StftMatrix result = transfer_copy.apply(*src_copy, mix);

        // Check if a newer request arrived while we were computing.
        // If so, skip posting this stale result — the next iteration will
        // compute the correct one.
        if (new_request_.load(std::memory_order_acquire)) continue;

        // Post result to main thread safely via Qt's queued connection.
        QMetaObject::invokeMethod(this,
            [this, mix, res = std::move(result), cfg = config_copy]() mutable {
                result_matrix_ = std::make_unique<eq::StftMatrix>(std::move(res));
                result_widget_->setMatrix(*result_matrix_, cfg);
                info_label_->setText(
                    QString::fromStdString(transfer_.describe(mix)));
                info_label_->setStyleSheet(
                    "color: #6ab4c8; font-size: 10px; letter-spacing: 1px;");
            },
            Qt::QueuedConnection);
    }
}

void MainWindow::setupUi()
{
    QWidget* central = new QWidget(this);
    setCentralWidget(central);

    QVBoxLayout* root = new QVBoxLayout(central);
    root->setSpacing(8);
    root->setContentsMargins(12, 12, 12, 12);

    // Title
    QLabel* title = new QLabel("SPECTRAL  ◆  TRANSFER", this);
    title->setStyleSheet(
        "font-size: 14px; font-weight: 500; color: #6ab4c8; letter-spacing: 8px;");
    root->addWidget(title);

    // Three spectrograms
    QHBoxLayout* spectro_row = new QHBoxLayout();
    spectro_row->setSpacing(8);

    auto makePanel = [&](const QString& label) {
        QWidget* panel = new QWidget(this);
        panel->setStyleSheet(
            "QWidget { background: #060c10; border: 0.5px solid #1a2a35; }");
        QVBoxLayout* layout = new QVBoxLayout(panel);
        layout->setContentsMargins(0, 0, 0, 0);
        layout->setSpacing(0);
        QLabel* lbl = new QLabel(label, panel);
        lbl->setStyleSheet(
            "color: #2a4a5a; font-size: 8px; letter-spacing: 4px;"
            "padding: 6px 10px 4px; border: none; background: transparent;");
        layout->addWidget(lbl);
        auto* widget = new eq::SpectrogramWidget(
            eq::SpectrogramWidget::Mode::ReadOnly, panel);
        layout->addWidget(widget, 1);
        spectro_row->addWidget(panel);
        return widget;
    };

    source_widget_ = makePanel("SOURCE  ·  INSTRUMENT / VOICE");
    target_widget_ = makePanel("TARGET  ·  NATURE / ENVIRONMENT");
    result_widget_ = makePanel("RESULT  ·  TRANSFERRED SPECTRUM");

    root->addLayout(spectro_row, 1);

    // Divider
    QFrame* div = new QFrame(this);
    div->setFixedHeight(1);
    div->setStyleSheet(
        "background: qlineargradient(x1:0,y1:0,x2:1,y2:0,"
        "stop:0 #090e12,stop:0.2 #1a2a35,stop:0.5 #6ab4c8,"
        "stop:0.8 #1a2a35,stop:1 #090e12);");
    root->addWidget(div);

    // Info bar
    info_label_ = new QLabel(
        "Load a source (instrument/voice) and a target (nature sound)", this);
    info_label_->setStyleSheet(
        "color: #2a4a5a; font-style: italic; letter-spacing: 1px; font-size: 10px;");
    root->addWidget(info_label_);

    // Mix slider
    QWidget* mix_panel = new QWidget(this);
    mix_panel->setStyleSheet(
        "QWidget { background: #060c10; border: 0.5px solid #1a2a35; }");
    QVBoxLayout* mix_layout = new QVBoxLayout(mix_panel);
    mix_layout->setContentsMargins(14, 10, 14, 10);
    mix_layout->setSpacing(6);

    QLabel* mix_title = new QLabel("MIX  ·  SPECTRAL TRANSFER AMOUNT", mix_panel);
    mix_title->setStyleSheet(
        "color: #2a4a5a; font-size: 8px; letter-spacing: 3px;"
        "border: none; background: transparent;");
    mix_layout->addWidget(mix_title);

    QLabel* mix_hint = new QLabel(
        "0.0 = source unchanged  ·  0.5 = blended  ·  1.0 = full target character",
        mix_panel);
    mix_hint->setStyleSheet(
        "color: #1a2a35; font-size: 8px; letter-spacing: 1px;"
        "border: none; background: transparent;");
    mix_layout->addWidget(mix_hint);

    QHBoxLayout* mix_row = new QHBoxLayout();
    mix_row->addWidget(new QLabel("0.0", mix_panel));

    mix_slider_ = new QSlider(Qt::Horizontal, mix_panel);
    mix_slider_->setRange(MIX_MIN, MIX_MAX);
    mix_slider_->setValue(MIX_DEFAULT);
    mix_slider_->setTickPosition(QSlider::TicksBelow);
    mix_slider_->setTickInterval(250);   // ticks at 0.0, 0.25, 0.5, 0.75, 1.0
    mix_slider_->setPageStep(100);       // click-to-position jumps 0.1 at a time
    mix_slider_->setSingleStep(10);      // arrow key steps 0.01
    mix_row->addWidget(mix_slider_);

    mix_row->addWidget(new QLabel("1.0", mix_panel));

    mix_label_ = new QLabel("0.80", mix_panel);
    mix_label_->setFixedWidth(100);
    mix_label_->setStyleSheet(
        "color: #6ab4c8; letter-spacing: 1px; border: none; background: transparent;");
    mix_row->addWidget(mix_label_);
    mix_layout->addLayout(mix_row);
    root->addWidget(mix_panel);
    mix_panel_ = mix_panel;

    // Buttons
    QHBoxLayout* btn_row = new QHBoxLayout();
    btn_row->setSpacing(8);

    load_src_button_ = new QPushButton("LOAD SOURCE", this);
    load_tgt_button_ = new QPushButton("LOAD TARGET", this);
    play_src_button_ = new QPushButton("▶  SOURCE",   this);
    play_res_button_ = new QPushButton("▶  RESULT",   this);
    stop_button_     = new QPushButton("■  STOP",     this);
    save_button_     = new QPushButton("SAVE RESULT", this);
    reset_button_    = new QPushButton("RESET",       this);

    stop_button_->setObjectName("stopBtn");
    stop_button_->setEnabled(false);

    btn_row->addWidget(load_src_button_);
    btn_row->addWidget(load_tgt_button_);
    btn_row->addStretch();
    btn_row->addWidget(play_src_button_);
    btn_row->addWidget(play_res_button_);
    btn_row->addWidget(stop_button_);
    btn_row->addWidget(save_button_);
    btn_row->addWidget(reset_button_);
    root->addLayout(btn_row);

    statusBar()->showMessage("Ready  ·  Load a source and a target file");

    // Connections
    connect(load_src_button_, &QPushButton::clicked, this, &MainWindow::onLoadSource);
    connect(load_tgt_button_, &QPushButton::clicked, this, &MainWindow::onLoadTarget);
    connect(play_src_button_, &QPushButton::clicked, this, &MainWindow::onPlaySource);
    connect(play_res_button_, &QPushButton::clicked, this, &MainWindow::onPlayResult);
    connect(stop_button_,     &QPushButton::clicked, this, &MainWindow::onStopPlayback);
    connect(reset_button_,    &QPushButton::clicked, this, &MainWindow::onReset);
    connect(mix_slider_,      &QSlider::valueChanged, this, &MainWindow::onMixChanged);
}

void MainWindow::setupMenuBar()
{
    QMenu* file_menu = menuBar()->addMenu("File");
    file_menu->addAction("Load Source...", QKeySequence::Open,
                         this, &MainWindow::onLoadSource);
    file_menu->addAction("Load Target...", QKeySequence(),
                         this, &MainWindow::onLoadTarget);
    file_menu->addSeparator();
    file_menu->addAction("Save Result...", QKeySequence::Save,
                         this, &MainWindow::onSaveResult);
    file_menu->addSeparator();
    file_menu->addAction("Quit", QKeySequence::Quit,
                         this, &QWidget::close);
}

// =============================================================================
// File loading
// =============================================================================

void MainWindow::loadFile(const QString& path, bool is_source)
{
    SF_INFO info{};
    SNDFILE* sf = sf_open(path.toStdString().c_str(), SFM_READ, &info);
    if (!sf) {
        QMessageBox::critical(this, "Error",
            QString("Could not open:\n%1").arg(path));
        return;
    }

    std::vector<float> samples(
        static_cast<std::size_t>(info.frames * info.channels));
    sf_readf_float(sf, samples.data(), info.frames);
    sf_close(sf);

    if (info.channels == 2) {
        std::vector<float> mono(static_cast<std::size_t>(info.frames));
        for (std::size_t i = 0; i < mono.size(); ++i)
            mono[i] = (samples[i * 2] + samples[i * 2 + 1]) * 0.5f;
        samples = std::move(mono);
    }

    const std::uint32_t sr = static_cast<std::uint32_t>(info.samplerate);

    if (is_source) {
        config_    = eq::StftConfig{ .sample_rate = sr };
        processor_ = std::make_unique<eq::StftProcessor>(config_);
        source_buffer_ = std::make_unique<eq::AudioBuffer>(
            std::move(samples), 1, sr);

        // Acquire unique (write) lock before modifying source_matrix_.
        // The worker holds a shared (read) lock during apply() — this
        // ensures we never write while the worker is reading.
        {
            std::unique_lock<std::shared_mutex> lock(source_mutex_);
            source_matrix_ = std::make_unique<eq::StftMatrix>(
                processor_->transform(*source_buffer_));
        }

        source_widget_->setMatrix(*source_matrix_, config_);
        source_file_path_ = path;
        statusBar()->showMessage(
            QString("Source: %1  |  %2 Hz  |  %3s")
                .arg(QFileInfo(path).fileName()).arg(sr)
                .arg(source_buffer_->duration_seconds(), 0, 'f', 2));
    } else {
        target_buffer_ = std::make_unique<eq::AudioBuffer>(
            std::move(samples), 1, sr);
        eq::StftConfig tgt_config{ .sample_rate = sr };
        eq::StftProcessor tgt_proc(tgt_config);
        target_matrix_ = std::make_unique<eq::StftMatrix>(
            tgt_proc.transform(*target_buffer_));
        // Learn spectral envelope from target
        transfer_.learn(*target_matrix_);
        target_widget_->setMatrix(*target_matrix_, tgt_config);
        target_file_path_ = path;
        statusBar()->showMessage(
            QString("Target: %1  |  %2 Hz  |  %3s — envelope learned")
                .arg(QFileInfo(path).fileName()).arg(sr)
                .arg(target_buffer_->duration_seconds(), 0, 'f', 2));
    }

    if (source_matrix_ && transfer_.has_target()) {
        worker_ready_.store(true);
        updateResult();
        setControlsEnabled(true);
        // Trigger initial worker update at current mix value
        const float mix =
            std::round(static_cast<float>(mix_slider_->value()) / 10.0f)
            / 100.0f;
        requestUpdate(mix);
    }
}

void MainWindow::onLoadSource() {
    const QString p = QFileDialog::getOpenFileName(
        this, "Load Source", QString(), "WAV Files (*.wav);;All Files (*)");
    if (!p.isEmpty()) loadFile(p, true);
}

void MainWindow::onLoadTarget() {
    const QString p = QFileDialog::getOpenFileName(
        this, "Load Target", QString(), "WAV Files (*.wav);;All Files (*)");
    if (!p.isEmpty()) loadFile(p, false);
}

// =============================================================================
// Processing
// =============================================================================

void MainWindow::updateResult()
{
    if (!source_matrix_ || !transfer_.has_target() || !processor_) return;

    const float mix =
        std::round(static_cast<float>(mix_slider_->value()) / 10.0f) / 100.0f;

    result_matrix_ = std::make_unique<eq::StftMatrix>(
        transfer_.apply(*source_matrix_, mix));
    result_widget_->setMatrix(*result_matrix_, config_);

    info_label_->setText(
        QString::fromStdString(transfer_.describe(mix)));
    info_label_->setStyleSheet(
        "color: #6ab4c8; font-size: 10px; letter-spacing: 1px;");
}

void MainWindow::onMixChanged(int)
{
    updateMixLabel();
    if (!worker_ready_.load()) return;
    const float mix =
        std::round(static_cast<float>(mix_slider_->value()) / 10.0f) / 100.0f;
    requestUpdate(mix);
}

void MainWindow::onMixDebounced()
{
    // No longer used — kept for MOC compatibility.
}

void MainWindow::updateMixLabel()
{
    // Round to 2 decimal places to avoid floating point display artifacts
    // e.g. 1000/1000.0f = 0.999999... displayed as 1.00 not 0.996
    const int   raw = mix_slider_->value();
    const float mix = std::round(static_cast<float>(raw) / 10.0f) / 100.0f;
    mix_label_->setText(QString("%1").arg(static_cast<double>(mix), 0, 'f', 2));
}

// =============================================================================
// Playback — pause/resume system
// =============================================================================

struct PbData {
    const float*              samples;
    std::size_t               total;
    std::atomic<std::size_t>* position;
    std::atomic<bool>*        stop_flag;
};

static int paCallback(const void*, void* output,
                      unsigned long frames,
                      const PaStreamCallbackTimeInfo*,
                      PaStreamCallbackFlags,
                      void* user_data)
{
    auto* pb  = static_cast<PbData*>(user_data);
    auto* out = static_cast<float*>(output);

    if (pb->stop_flag->load()) {
        std::fill(out, out + frames, 0.0f);
        return paComplete;
    }

    std::size_t pos = pb->position->load();
    for (unsigned long i = 0; i < frames; ++i) {
        out[i] = (pos < pb->total) ? pb->samples[pos++] : 0.0f;
    }
    pb->position->store(pos);
    return pos >= pb->total ? paComplete : paContinue;
}

void MainWindow::stopPlayback()
{
    if (playback_thread_.joinable()) {
        playback_thread_.request_stop();
        stop_playback_flag_.store(true);
        playback_thread_.join();
    }
    stop_playback_flag_.store(false);
    playback_state_ = PlaybackState::Stopped;
}

void MainWindow::playBufferOnThread(const float*    samples,
                                     std::size_t     n_samples,
                                     std::uint32_t   sample_rate,
                                     std::stop_token stop_token)
{
    Pa_Initialize();
    PbData pb{ samples, n_samples, &playback_position_, &stop_playback_flag_ };
    PaStream* stream = nullptr;
    Pa_OpenDefaultStream(&stream, 0, 1, paFloat32,
                         sample_rate, 512, paCallback, &pb);
    Pa_StartStream(stream);

    while (Pa_IsStreamActive(stream) == 1 && !stop_token.stop_requested()) {
        Pa_Sleep(50);
    }

    Pa_StopStream(stream);
    Pa_CloseStream(stream);
    Pa_Terminate();

    QMetaObject::invokeMethod(this, [this]() {
        // If stopped naturally (end of file), reset position
        if (!stop_playback_flag_.load()) {
            playback_position_.store(0);
            playback_state_ = PlaybackState::Stopped;
        } else {
            // Paused — keep position
            playback_state_ = PlaybackState::Paused;
        }
        updatePlaybackButtons();
    }, Qt::QueuedConnection);
}

void MainWindow::startPlayback(const float*   samples,
                                std::size_t    n_samples,
                                std::uint32_t  sample_rate,
                                bool           is_result)
{
    // If pausing the same track, stop and save position
    if (playback_state_ == PlaybackState::Playing) {
        stop_playback_flag_.store(true);
        playback_thread_.request_stop();
        playback_thread_.join();
        stop_playback_flag_.store(false);
        playback_state_ = PlaybackState::Paused;
        updatePlaybackButtons();
        return;
    }

    // If resuming different track, reset position
    if (playing_result_ != is_result) {
        playback_position_.store(0);
    }

    playing_result_ = is_result;
    playback_state_ = PlaybackState::Playing;
    stop_playback_flag_.store(false);
    updatePlaybackButtons();

    playback_thread_ = std::jthread(
        [this, samples, n_samples, sample_rate](std::stop_token st) {
            playBufferOnThread(samples, n_samples, sample_rate, st);
        });
}

void MainWindow::onPlaySource()
{
    if (!source_buffer_) return;

    auto buf = std::make_shared<std::vector<float>>(
        source_buffer_->samples().begin(),
        source_buffer_->samples().end());
    current_play_buffer_ = buf;
    current_play_sr_     = source_buffer_->sample_rate();

    startPlayback(buf->data(), buf->size(),
                  current_play_sr_, false);
}

void MainWindow::onPlayResult()
{
    if (!result_matrix_ || !processor_) return;

    // Reconstruct only if not already cached for this track
    if (!current_play_buffer_ || !playing_result_) {
        const eq::AudioBuffer result =
            processor_->reconstruct(*result_matrix_);
        current_play_buffer_ = std::make_shared<std::vector<float>>(
            result.samples().begin(), result.samples().end());
        current_play_sr_ = result.sample_rate();
    }

    startPlayback(current_play_buffer_->data(),
                  current_play_buffer_->size(),
                  current_play_sr_, true);
}

void MainWindow::onStopPlayback()
{
    stop_playback_flag_.store(true);
    if (playback_thread_.joinable()) {
        playback_thread_.request_stop();
        playback_thread_.join();
    }
    stop_playback_flag_.store(false);
    playback_state_ = PlaybackState::Paused;
    updatePlaybackButtons();
}

void MainWindow::updatePlaybackButtons()
{
    const bool playing = playback_state_ == PlaybackState::Playing;
    const bool paused  = playback_state_ == PlaybackState::Paused;

    stop_button_->setEnabled(playing);

    if (playing) {
        if (playing_result_) {
            play_res_button_->setText("⏸  RESULT");
            play_src_button_->setText("▶  SOURCE");
        } else {
            play_src_button_->setText("⏸  SOURCE");
            play_res_button_->setText("▶  RESULT");
        }
    } else {
        play_src_button_->setText(
            (paused && !playing_result_) ? "▶  RESUME" : "▶  SOURCE");
        play_res_button_->setText(
            (paused && playing_result_)  ? "▶  RESUME" : "▶  RESULT");
    }
}

void MainWindow::onSaveResult()
{
    if (!result_matrix_ || !processor_) return;

    const QString path = QFileDialog::getSaveFileName(
        this, "Save Result",
        QFileInfo(source_file_path_).baseName() + "_transferred.wav",
        "WAV Files (*.wav)");
    if (path.isEmpty()) return;

    const eq::AudioBuffer result =
        processor_->reconstruct(*result_matrix_);

    SF_INFO info{};
    info.frames     = static_cast<sf_count_t>(result.n_frames());
    info.samplerate = static_cast<int>(result.sample_rate());
    info.channels   = 1;
    info.format     = SF_FORMAT_WAV | SF_FORMAT_PCM_16;

    SNDFILE* sf = sf_open(path.toStdString().c_str(), SFM_WRITE, &info);
    if (!sf) {
        QMessageBox::critical(this, "Error",
            QString("Could not save:\n%1").arg(path));
        return;
    }
    sf_writef_float(sf, result.samples().data(),
                    static_cast<sf_count_t>(result.n_frames()));
    sf_close(sf);
    statusBar()->showMessage(
        QString("Saved: %1").arg(QFileInfo(path).fileName()));
}

void MainWindow::onReset()
{
    stopPlayback();
    playback_position_.store(0);

    // Disable worker before clearing source_matrix_
    worker_ready_.store(false);

    {
        std::unique_lock<std::shared_mutex> lock(source_mutex_);
        source_buffer_.reset();
        source_matrix_.reset();
    }

    target_buffer_.reset();
    target_matrix_.reset();
    result_matrix_.reset();
    current_play_buffer_.reset();

    source_widget_->clearMatrix();
    target_widget_->clearMatrix();
    result_widget_->clearMatrix();

    mix_slider_->setValue(MIX_DEFAULT);
    info_label_->setText(
        "Load a source (instrument/voice) and a target (nature sound)");
    info_label_->setStyleSheet(
        "color: #2a4a5a; font-style: italic; font-size: 10px;");

    setControlsEnabled(false);
    statusBar()->showMessage("Reset  ·  All files cleared");
}

void MainWindow::setControlsEnabled(bool enabled)
{
    play_src_button_->setEnabled(enabled && source_buffer_ != nullptr);
    play_res_button_->setEnabled(enabled && result_matrix_ != nullptr);
    save_button_->setEnabled(enabled && result_matrix_ != nullptr);
    reset_button_->setEnabled(true);
    mix_slider_->setEnabled(enabled);
}

} // namespace st