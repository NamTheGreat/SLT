import 'dart:async';
import 'dart:convert';
import 'package:http/http.dart' as http;

class LLMTranslator {
  final String apiKey;
  final String endpoint;
  final String model;

  static const String systemPrompt =
      "You are a sign language gloss translator. Convert gloss sequences into natural, "
      "grammatical English sentences. Sign language gloss uses capitalized words in signing order, "
      "often omitting articles and auxiliary verbs.\n\n"
      "Examples:\n"
      "- Gloss: HELLO HOW YOU -> Hello, how are you?\n"
      "- Gloss: I WANT WATER -> I would like some water.\n"
      "- Gloss: WHERE BATHROOM -> Where is the bathroom?\n\n"
      "Output ONLY the English sentence. No quotes, no explanations.";

  LLMTranslator({
    this.apiKey = '',
    this.endpoint = 'https://api.anthropic.com/v1/messages',
    this.model = 'claude-3-5-haiku-20241022',
  });

  Future<String> translateGlossToEnglish(List<String> glossSequence) async {
    if (glossSequence.isEmpty) return '';

    if (apiKey.isEmpty) {
      return fallbackCleanup(glossSequence);
    }

    int maxRetries = 3;
    Duration delay = const Duration(milliseconds: 1000);

    for (int attempt = 0; attempt < maxRetries; attempt++) {
      try {
        final response = await http.post(
          Uri.parse(endpoint),
          headers: {
            'x-api-key': apiKey,
            'anthropic-version': '2023-06-01',
            'content-type': 'application/json',
          },
          body: json.encode({
            'model': model,
            'max_tokens': 100,
            'system': systemPrompt,
            'messages': [
              {
                'role': 'user',
                'content': 'Gloss: ${glossSequence.join(" ")}',
              }
            ],
          }),
        ).timeout(const Duration(seconds: 10));

        if (response.statusCode == 200) {
          final Map<String, dynamic> data = json.decode(response.body);
          if (data.containsKey('content') && (data['content'] as List).isNotEmpty) {
            return data['content'][0]['text'].toString().trim();
          }
        }
      } catch (e) {
        if (attempt == maxRetries - 1) {
          print('[LLMTranslator] Anthropic request failed after retries: $e');
        } else {
          await Future.delayed(delay);
          delay *= 2;
        }
      }
    }

    return fallbackCleanup(glossSequence);
  }

  static String fallbackCleanup(List<String> glossSequence) {
    if (glossSequence.isEmpty) return '';
    final String raw = glossSequence.join(' ').toLowerCase();
    return raw[0].toUpperCase() + raw.substring(1) + '.';
  }
}
