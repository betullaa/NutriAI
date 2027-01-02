import 'dart:convert';

const chatMessageMax = 1000;
const chatHistoryMax = 10;
const chatHistoryContentMax = 2000;
const chatBodyMaxBytes = 64 * 1024;
const chatRequestTimeout = Duration(seconds: 120);

String encodeChatRequest(String message, List<Map<String, String>> messages) {
  if (message.runes.length > chatMessageMax) {
    throw ArgumentError('Sohbet mesajı karakter sınırını aştı.');
  }
  final start = messages.length > chatHistoryMax
      ? messages.length - chatHistoryMax
      : 0;
  final history = [
    for (final item in messages.skip(start))
      {
        'role': item['role']!,
        'content': String.fromCharCodes(
          item['content']!.runes.take(chatHistoryContentMax),
        ),
      },
  ];
  while (true) {
    final body = jsonEncode({'message': message, 'history': history});
    if (utf8.encode(body).length <= chatBodyMaxBytes) return body;
    // Keep complete turns when discarding old context.
    history.removeAt(0);
    if (history.isNotEmpty && history.first['role'] == 'assistant') {
      history.removeAt(0);
    }
  }
}
