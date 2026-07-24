import 'dart:async';
import 'dart:convert';
import 'package:http/http.dart' as http;

/// LLM Translator service supporting Mistral AI API & local OpenAI-compatible endpoints (e.g. Ollama).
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
    this.endpoint = 'https://api.mistral.ai/v1/chat/completions',
    this.model = 'mistral-small-latest',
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
        final Map<String, String> headers = {
          'Content-Type': 'application/json',
        };

        if (apiKey.isNotEmpty) {
          headers['Authorization'] = 'Bearer $apiKey';
        }

        final response = await http.post(
          Uri.parse(endpoint),
          headers: headers,
          body: json.encode({
            'model': model,
            'max_tokens': 100,
            'temperature': 0.2,
            'messages': [
              {
                'role': 'system',
                'content': systemPrompt,
              },
              {
                'role': 'user',
                'content': 'Gloss: ${glossSequence.join(" ")}',
              }
            ],
          }),
        ).timeout(const Duration(seconds: 10));

        if (response.statusCode == 200) {
          final Map<String, dynamic> data = json.decode(response.body);
          if (data.containsKey('choices') && (data['choices'] as List).isNotEmpty) {
            final choice = data['choices'][0];
            if (choice.containsKey('message') && choice['message'].containsKey('content')) {
              return choice['message']['content'].toString().trim();
            }
          }
        }
      } catch (e) {
        if (attempt == maxRetries - 1) {
          print('[LLMTranslator] Mistral request failed after retries: $e');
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
