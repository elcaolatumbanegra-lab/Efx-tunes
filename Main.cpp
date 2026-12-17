#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
using namespace juce;
static const char* ids[]   = {"afi","vel","aire","bri","bel","eco","mix"};
static const char* names[] = {"Afinacion","Velocidad","Aire","Brillo","Belleza","Eco","Mezcla"};
static const float defs[]  = {100,80,35,35,40,20,100};

struct EfxGil : AudioProcessor {
  AudioProcessorValueTreeState p;
  static constexpr int N = 16384, W = 1024;
  float ring[N] {}, mono[N] {}, f0 = 0, off = 0, ratio = 1, phase = 0, win = 1024;
  int wr = 0, count = 0; double sr = 44100;
  using F = dsp::ProcessorDuplicator<dsp::IIR::Filter<float>, dsp::IIR::Coefficients<float>>;
  F hp, bri, air; dsp::Compressor<float> comp; dsp::Chorus<float> dbl; Reverb rev;

  static AudioProcessorValueTreeState::ParameterLayout layout() {
    AudioProcessorValueTreeState::ParameterLayout l;
    for (int i = 0; i < 7; ++i) l.add(std::make_unique<AudioParameterFloat>(ParameterID{ids[i],1}, names[i], 0.f, 100.f, defs[i]));
    l.add(std::make_unique<AudioParameterChoice>(ParameterID{"key",1}, "Tono", StringArray{"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"}, 0));
    l.add(std::make_unique<AudioParameterChoice>(ParameterID{"scale",1}, "Escala", StringArray{"Mayor","Menor","Cromatica"}, 0));
    return l;
  }
  EfxGil() : AudioProcessor(BusesProperties().withInput("In", AudioChannelSet::stereo()).withOutput("Out", AudioChannelSet::stereo())),
    p(*this, nullptr, "state", layout()) {}
  float v(const char* id) { return p.getRawParameterValue(id)->load(); }

  void prepareToPlay(double rate, int block) override {
    sr = rate; dsp::ProcessSpec s{rate, (uint32) block, 2};
    hp.prepare(s); bri.prepare(s); air.prepare(s); comp.prepare(s); dbl.prepare(s);
    *hp.state = *dsp::IIR::Coefficients<float>::makeHighPass(rate, 80.f);
    rev.setSampleRate(rate); rev.reset();
    zeromem(ring, sizeof(ring)); zeromem(mono, sizeof(mono)); wr = count = 0; off = 0; ratio = 1; phase = 0;
  }
  void releaseResources() override {}
  bool isBusesLayoutSupported(const BusesLayout& b) const override {
    return b.getMainInputChannelSet() == AudioChannelSet::stereo() && b.getMainOutputChannelSet() == AudioChannelSet::stereo();
  }

  // Deteccion de tono (YIN) sobre audio reducido x4
  void detect() {
    static constexpr int M = 384; float d[1200], c[200];
    double r = sr / 4; int lo = (int)(r / 900), hi = jmin(198, (int)(r / 70)), len = M + hi + 2;
    int start = wr - len * 4; float e = 0;
    for (int i = 0; i < len; ++i) { float a = 0; for (int k = 0; k < 4; ++k) a += mono[(start + i*4 + k + N) % N]; d[i] = a / 4; }
    f0 = 0; for (int i = 0; i < M; ++i) e += d[i]*d[i];
    if (e / M < 1e-5f) return;
    float sum = 0; c[0] = 1;
    for (int t = 1; t <= hi + 1; ++t) { float q = 0; for (int i = 0; i < M; ++i) { float x = d[i] - d[i+t]; q += x*x; } sum += q; c[t] = sum > 0 ? q*t/sum : 1; }
    for (int t = jmax(2, lo); t <= hi; ++t) if (c[t] < 0.18f) {
      while (t < hi && c[t+1] < c[t]) ++t;
      float a = c[t-1], b = c[t], g = c[t+1], den = a - 2*b + g;
      f0 = (float)(r / (t + (den != 0 ? (a - g) / (2*den) : 0))); break;
    }
  }
  void retune(int hop) {
    if (f0 <= 0) { off = 0; ratio = 1; return; }
    static const int sets[3] = {0xAB5, 0x5AD, 0xFFF};
    int key = (int) v("key"), set = sets[(int) v("scale")];
    float m = 69 + 12 * std::log2(f0 / 440), best = 99;
    for (int n = (int) m - 3; n <= (int) m + 4; ++n)
      if ((set >> ((n - key + 120) % 12) & 1) && std::abs(n - m) < std::abs(best)) best = n - m;
    float tau = 0.001f + (100 - v("vel")) * 0.002f;
    off += (best * v("afi") / 100 - off) * (1 - std::exp(-hop / (float) sr / tau));
    ratio = std::pow(2.f, off / 12);
    float period = (float) sr / f0, target = period * std::floor(1024 / period) ;
    win += (jlimit(512.f, 2048.f, target * 1.f) - win) * 0.05f;
  }
  float read(float delay) {
    float pos = wr - delay; if (pos < 0) pos += N;
    int i = (int) pos; float f = pos - i;
    return ring[i % N] * (1 - f) + ring[(i + 1) % N] * f;
  }

  void processBlock(AudioBuffer<float>& b, MidiBuffer&) override {
    ScopedNoDenormals nd;
    auto* L = b.getWritePointer(0); auto* R = b.getWritePointer(1);
    float mix = v("mix") / 100;
    for (int i = 0; i < b.getNumSamples(); ++i) {
      float in = 0.5f * (L[i] + R[i]);
      ring[wr] = mono[wr] = in;
      if (++count >= 256) { count = 0; detect(); retune(256); }
      phase += (1 - ratio) / win; phase -= std::floor(phase);
      float q = phase + 0.5f; q -= std::floor(q);
      float g = std::sin(MathConstants<float>::pi * phase); g *= g;
      float wet = read(phase * win + 2) * g + read(q * win + 2) * (1 - g);
      L[i] = R[i] = wet * mix + in * (1 - mix);
      wr = (wr + 1) % N;
    }
    float bel = v("bel") / 100;
    *bri.state = dsp::IIR::ArrayCoefficients<float>::makePeakFilter(sr, 4500.f, 0.8f, Decibels::decibelsToGain(v("bri") * 0.09f));
    *air.state = dsp::IIR::ArrayCoefficients<float>::makeHighShelf(sr, 11000.f, 0.7f, Decibels::decibelsToGain(v("aire") * 0.12f));
    comp.setThreshold(-10 - bel*18); comp.setRatio(1 + bel*3); comp.setAttack(8); comp.setRelease(150);
    dbl.setRate(0.4f); dbl.setDepth(0.15f); dbl.setCentreDelay(14); dbl.setFeedback(0); dbl.setMix(bel * 0.35f);
    dsp::AudioBlock<float> blk(b); dsp::ProcessContextReplacing<float> c(blk);
    hp.process(c); bri.process(c); air.process(c); comp.process(c); dbl.process(c);
    Reverb::Parameters rp; rp.roomSize = 0.6f; rp.damping = 0.4f; rp.dryLevel = 0.5f; rp.wetLevel = v("eco") * 0.003f; rp.width = 1;
    rev.setParameters(rp); rev.processStereo(L, R, b.getNumSamples());
  }

  AudioProcessorEditor* createEditor() override;
  bool hasEditor() const override { return true; }
  const String getName() const override { return "Efx Gil"; }
  bool acceptsMidi() const override { return false; }
  bool producesMidi() const override { return false; }
  double getTailLengthSeconds() const override { return 2.0; }
  int getNumPrograms() override { return 1; }
  int getCurrentProgram() override { return 0; }
  void setCurrentProgram(int) override {}
  const String getProgramName(int) override { return {}; }
  void changeProgramName(int, const String&) override {}
  void getStateInformation(MemoryBlock& m) override { if (auto x = p.copyState().createXml()) copyXmlToBinary(*x, m); }
  void setStateInformation(const void* d, int n) override { if (auto x = getXmlFromBinary(d, n)) p.replaceState(ValueTree::fromXml(*x)); }
};

struct Editor : AudioProcessorEditor {
  Slider s[7]; Label l[7]; ComboBox key, scale;
  std::unique_ptr<AudioProcessorValueTreeState::SliderAttachment> sa[7];
  std::unique_ptr<AudioProcessorValueTreeState::ComboBoxAttachment> ka, ca;
  Editor(EfxGil& g) : AudioProcessorEditor(g) {
    for (int i = 0; i < 7; ++i) {
      s[i].setSliderStyle(Slider::RotaryHorizontalVerticalDrag);
      s[i].setTextBoxStyle(Slider::TextBoxBelow, false, 60, 18);
      s[i].setColour(Slider::rotarySliderFillColourId, Colour(0xffff5fa2));
      s[i].setColour(Slider::rotarySliderOutlineColourId, Colour(0xff2c2c31));
      s[i].setColour(Slider::thumbColourId, Colours::white);
      l[i].setText(names[i], dontSendNotification); l[i].setJustificationType(Justification::centred);
      addAndMakeVisible(s[i]); addAndMakeVisible(l[i]);
      sa[i] = std::make_unique<AudioProcessorValueTreeState::SliderAttachment>(g.p, ids[i], s[i]);
      s[i].setNumDecimalPlacesToDisplay(0);
    }
    for (auto* c : {&key, &scale}) addAndMakeVisible(c);
    key.addItemList(g.p.getParameter("key")->getAllValueStrings(), 1);
    scale.addItemList(g.p.getParameter("scale")->getAllValueStrings(), 1);
    ka = std::make_unique<AudioProcessorValueTreeState::ComboBoxAttachment>(g.p, "key", key);
    ca = std::make_unique<AudioProcessorValueTreeState::ComboBoxAttachment>(g.p, "scale", scale);
    setSize(520, 340);
  }
  void paint(Graphics& g) override {
    g.fillAll(Colours::black); g.setColour(Colour(0xffa56bff));
    g.setFont(FontOptions(34.f, Font::bold)); g.drawText("Efx Gil", 20, 10, 250, 50, Justification::centredLeft);
  }
  void resized() override {
    key.setBounds(280, 22, 80, 28); scale.setBounds(370, 22, 130, 28);
    for (int i = 0; i < 7; ++i) {
      int x = 20 + (i % 4) * 120 + (i >= 4 ? 60 : 0), y = 75 + (i / 4) * 130;
      l[i].setBounds(x, y, 120, 20); s[i].setBounds(x + 15, y + 20, 90, 100);
    }
  }
};
AudioProcessorEditor* EfxGil::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new EfxGil(); }
