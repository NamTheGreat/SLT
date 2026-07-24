enum EventType {
  none,
  signCommitted,
  sentenceReady,
}

class GlossEvent {
  final EventType eventType;
  final String? sign;
  final List<String>? buffer;
  final List<String>? gloss;

  const GlossEvent({
    required this.eventType,
    this.sign,
    this.buffer,
    this.gloss,
  });

  @override
  String toString() {
    return 'GlossEvent(eventType: $eventType, sign: $sign, buffer: $buffer, gloss: $gloss)';
  }
}
