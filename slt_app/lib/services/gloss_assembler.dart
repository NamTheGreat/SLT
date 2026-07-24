import '../models/gloss_event.dart';

/// State machine for accumulating stable recognized signs into gloss sequences and detecting sentence boundaries.
class GlossAssembler {
  final double confidenceThreshold;
  final int cooldownFrames;
  final int minRepeatFrames;
  final double pauseTimeoutMs;

  final List<String> _buffer = [];
  String? _currentSign;
  int _currentCount = 0;
  int _cooldown = 0;
  double _lastSignTimeMs = DateTime.now().millisecondsSinceEpoch.toDouble();

  GlossAssembler({
    this.confidenceThreshold = 0.75,
    this.cooldownFrames = 12,
    this.minRepeatFrames = 4,
    this.pauseTimeoutMs = 2500,
  });

  GlossEvent process(String label, double confidence) {
    final double now = DateTime.now().millisecondsSinceEpoch.toDouble();

    // Check for pause -> sentence ready
    if (_buffer.isNotEmpty && (now - _lastSignTimeMs) > pauseTimeoutMs) {
      final event = GlossEvent(
        eventType: EventType.sentenceReady,
        gloss: List<String>.from(_buffer),
      );
      _buffer.clear();
      return event;
    }

    if (label == 'NO_SIGN' || confidence < confidenceThreshold) {
      _currentSign = null;
      _currentCount = 0;
      return const GlossEvent(eventType: EventType.none);
    }

    // Track sign stability
    if (label == _currentSign) {
      _currentCount++;
    } else {
      _currentSign = label;
      _currentCount = 1;
    }

    // Cooldown active
    if (_cooldown > 0) {
      _cooldown--;
      return const GlossEvent(eventType: EventType.none);
    }

    // Commit sign if stable long enough
    if (_currentCount >= minRepeatFrames) {
      _buffer.add(label);
      _cooldown = cooldownFrames;
      _lastSignTimeMs = now;
      return GlossEvent(
        eventType: EventType.signCommitted,
        sign: label,
        buffer: List<String>.from(_buffer),
      );
    }

    return const GlossEvent(eventType: EventType.none);
  }

  GlossEvent? flush() {
    if (_buffer.isEmpty) {
      return null;
    }
    final event = GlossEvent(
      eventType: EventType.sentenceReady,
      gloss: List<String>.from(_buffer),
    );
    _buffer.clear();
    return event;
  }

  void reset() {
    _buffer.clear();
    _currentSign = null;
    _currentCount = 0;
    _cooldown = 0;
  }

  List<String> get currentBuffer => List.unmodifiable(_buffer);
}
