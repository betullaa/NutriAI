import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:http/http.dart' as http;
import 'package:http_parser/http_parser.dart';

import 'app/theme.dart';

void main() {
  runApp(const NutriApp());
}

class NutriApp extends StatelessWidget {
  const NutriApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'NutriAI',
      debugShowCheckedModeBanner: false,
      theme: NutriTheme.lightTheme,
      home: const NutriHomeScreen(),
    );
  }
}

class NutriHomeScreen extends StatefulWidget {
  const NutriHomeScreen({
    super.key,
    this.httpClient,
    this.imagePicker,
  });

  final http.Client? httpClient;
  final ImagePicker? imagePicker;

  @override
  State<NutriHomeScreen> createState() => _NutriHomeScreenState();
}

class _NutriHomeScreenState extends State<NutriHomeScreen> {
  static const Color _purple = Color(0xFF7C3AED);
  static const Color _darkPurple = Color(0xFF5B21B6);
  static const Color _yellow = Color(0xFFFACC15);
  static const Color _ink = Color(0xFF251747);
  static const Color _muted = Color(0xFF766B8D);
  static const Color _background = Color(0xFFF9F7FF);

  int _selectedIndex = 0;
  late http.Client _httpClient;
  late bool _ownsHttpClient;
  late ImagePicker _imagePicker;
  Uint8List? _selectedImageBytes;
  String? _selectedImageName;
  bool _isPickingImage = false;
  bool _isAnalyzing = false;
  Map<String, dynamic>? _analysisResult;
  String? _analysisError;

  // Sohbet durumu: Kullanıcı ve asistan mesajları sekmeler arasında korunur.
  final TextEditingController _chatController = TextEditingController();
  final ScrollController _chatScrollController = ScrollController();
  final List<Map<String, String>> _chatMessages = [];
  bool _isSendingChat = false;
  String? _chatError;

  // Yerel Chrome denemesi için: telefon/emülatör bağlantısı daha sonra ayarlanacak.
  static const String _apiUrl = 'http://127.0.0.1:8000/api/food/analyze';
  static const String _chatApiUrl = 'http://127.0.0.1:8000/api/chat/send';

  MediaType? _imageContentType(String fileName) {
    final name = fileName.toLowerCase();
    if (name.endsWith('.jpg') || name.endsWith('.jpeg')) {
      return MediaType('image', 'jpeg');
    }
    if (name.endsWith('.png')) return MediaType('image', 'png');
    if (name.endsWith('.webp')) return MediaType('image', 'webp');
    return null;
  }

  Future<void> _analyzeSelectedImage() async {
    if (_isAnalyzing || _selectedImageBytes == null) return;

    final bytes = _selectedImageBytes!;
    final name = _selectedImageName ?? 'yemek.jpg';
    final contentType = _imageContentType(name);
    if (contentType == null) {
      setState(() => _analysisError = 'JPG, PNG veya WebP fotoğraf seçmelisin.');
      return;
    }
    if (bytes.lengthInBytes > 10 * 1024 * 1024) {
      setState(() => _analysisError = 'Fotoğraf 10 MB sınırını aşıyor.');
      return;
    }

    setState(() {
      _isAnalyzing = true;
      _analysisError = null;
      _analysisResult = null;
    });

    try {
      final request = http.MultipartRequest('POST', Uri.parse(_apiUrl));
      request.files.add(http.MultipartFile.fromBytes(
        'image',
        bytes,
        filename: name,
        contentType: contentType,
      ));

      final streamed = await _httpClient
          .send(request)
          .timeout(const Duration(seconds: 60));
      final response = await http.Response.fromStream(streamed)
          .timeout(const Duration(seconds: 60));

      // JSON olmayan yanıtlar (ör. düz metin 500 gövdesi) güvenle null olur.
      dynamic decoded;
      try {
        decoded = jsonDecode(utf8.decode(response.bodyBytes, allowMalformed: true));
      } catch (_) {
        decoded = null;
      }

      if (response.statusCode != 200) {
        throw _AnalysisRequestException(
            _httpErrorMessage(response.statusCode, decoded));
      }
      if (decoded is! Map<String, dynamic>) {
        throw const _AnalysisRequestException(
            'Sunucudan beklenmeyen bir yanıt alındı. Lütfen tekrar dene.');
      }
      if (!mounted) return;
      setState(() => _analysisResult = decoded);
    } on TimeoutException {
      if (!mounted) return;
      setState(() {
        _analysisError = 'Analiz isteği zaman aşımına uğradı. Sunucu yoğun '
            'olabilir; lütfen biraz sonra tekrar dene.';
      });
    } on _AnalysisRequestException catch (error) {
      if (!mounted) return;
      setState(() => _analysisError = error.message);
    } on http.ClientException {
      if (!mounted) return;
      setState(() {
        _analysisError = 'Sunucuya bağlanılamadı. FastAPI sunucusunun açık '
            'olduğunu ve bağlantını kontrol et.';
      });
    } catch (_) {
      if (!mounted) return;
      setState(() {
        _analysisError =
            'Analiz sırasında beklenmeyen bir hata oluştu. Lütfen tekrar dene.';
      });
    } finally {
      if (mounted) setState(() => _isAnalyzing = false);
    }
  }

  String _percent(dynamic raw) {
    if (raw is! num || !raw.isFinite || raw < 0 || raw > 1) return '—';
    return '%${(raw * 100).toStringAsFixed(2).replaceAll('.', ',')}';
  }

  /// HTTP hata yanıtını kullanıcıya gösterilecek güvenli metne çevirir.
  /// Teknik ayrıntılar (traceback, dosya yolu vb.) gösterilmez.
  String _httpErrorMessage(int statusCode, dynamic decoded) {
    final detail = decoded is Map ? _safeServerText(decoded['detail']) : null;

    if (statusCode == 422) {
      return detail ??
          'Fotoğraf sunucu tarafından doğrulanamadı. Lütfen geçerli bir '
              'JPG, PNG veya WebP yemek fotoğrafı seç.';
    }
    if (statusCode >= 500) {
      return 'Sunucuda bir hata oluştu ve analiz tamamlanamadı. '
          'Lütfen biraz sonra tekrar dene.';
    }
    return detail ??
        'İstek sunucu tarafından kabul edilmedi (HTTP $statusCode). '
            'Lütfen tekrar dene.';
  }

  /// Yalnızca kısa, düz metin sunucu açıklamalarını kabul eder.
  /// FastAPI'nin liste/nesne biçimindeki doğrulama ayrıntıları reddedilir.
  String? _safeServerText(dynamic raw, {int maxLength = 300}) {
    if (raw is! String) return null;
    final text = raw.trim();
    if (text.isEmpty || text.length > maxLength) return null;
    final lower = text.toLowerCase();
    if (lower.contains('traceback') ||
        lower.contains('file "') ||
        text.contains('\\')) {
      return null;
    }
    return text;
  }

  /// API status alanını çözümler. Bilinmeyen değerler başarılı tahmin
  /// olarak gösterilmez.
  String _resolveAnalysisStatus(Map<String, dynamic> result) {
    final placeholder = result['is_placeholder'] == true;
    final raw = result['status'];

    if (raw == null) {
      // Geriye dönük uyumluluk: status yoksa is_placeholder belirleyicidir.
      return placeholder ? 'placeholder' : 'predicted';
    }
    if (raw == 'predicted') return placeholder ? 'placeholder' : 'predicted';
    if (raw == 'not_food' || raw == 'uncertain' || raw == 'error') {
      return raw as String;
    }
    return 'unknown';
  }

  String _resolveFoodTitle(Map<String, dynamic> result) {
    final displayName = result['display_name'];
    if (displayName is String && displayName.trim().isNotEmpty) {
      return displayName.trim();
    }
    final foodName = result['food_name'];
    if (foodName is String) {
      final name = foodName.trim();
      if (name.isNotEmpty && name.toLowerCase() != 'tanımlanamadı') {
        return name;
      }
    }
    return 'Bilinmeyen yemek';
  }

  /// top3_predictions listesindeki öğeleri doğrular; geçerli yemek adı
  /// bulunmayanları eler ve en fazla üç öğe döndürür.
  List<_TopPredictionItem> _extractValidTop3(dynamic rawPredictions) {
    if (rawPredictions is! List) return const <_TopPredictionItem>[];

    final validItems = <_TopPredictionItem>[];
    for (final rawItem in rawPredictions) {
      if (rawItem is! Map) continue;

      final name = _resolvePredictionItemName(rawItem);
      if (name == null) continue;

      final rawConf = rawItem['confidence'];
      final double? validConf =
          (rawConf is num && rawConf.isFinite && rawConf > 0 && rawConf <= 1)
              ? rawConf.toDouble()
              : null;

      validItems.add(_TopPredictionItem(name: name, confidence: validConf));
      if (validItems.length == 3) break;
    }
    return validItems;
  }

  String? _resolvePredictionItemName(Map<dynamic, dynamic> item) {
    for (final key in const ['display_name', 'class_name']) {
      final candidate = item[key];
      if (candidate is String) {
        final trimmed = candidate.trim();
        if (trimmed.isNotEmpty && trimmed.toLowerCase() != 'tanımlanamadı') {
          return trimmed;
        }
      }
    }
    return null;
  }

  /// Model kaynağını çözümler. Açık source alanı her zaman önceliklidir;
  /// eski dolaylı kural yalnızca yeni sözleşme alanları hiç olmadığında çalışır.
  _AnalysisSource _resolveModelSource(
    Map<String, dynamic> result, {
    required bool hasValidTop3,
  }) {
    final hasSourceKey = result.containsKey('source');
    final hasMeasuredKey = result.containsKey('confidence_measured');

    if (hasSourceKey) {
      final rawSource = result['source'];
      if (rawSource == 'mobilenet') return _AnalysisSource.mobilenet;
      if (rawSource == 'ollama') return _AnalysisSource.ollama;
      if (rawSource == 'hybrid') return _AnalysisSource.hybrid;
      return _AnalysisSource.unknown;
    }

    if (hasMeasuredKey) {
      return _AnalysisSource.unknown;
    }

    final energy = result['energy_score'];
    if (energy is num && energy.isFinite && hasValidTop3) {
      return _AnalysisSource.mobilenet;
    }
    return _AnalysisSource.ollama;
  }

  /// Ham model puanının gösterilip gösterilemeyeceğini belirler.
  /// Ollama ve unknown kaynaklarında hiçbir koşulda güven puanı gösterilmez.
  bool _resolveHasMeasuredScore(
    Map<String, dynamic> result,
    _AnalysisSource source,
  ) {
    if (source != _AnalysisSource.mobilenet &&
        source != _AnalysisSource.hybrid) {
      return false;
    }

    final confidence = result['confidence'];
    final hasValidConfidence = confidence is num &&
        confidence.isFinite &&
        confidence > 0 &&
        confidence <= 1;
    if (!hasValidConfidence) return false;

    if (result.containsKey('confidence_measured')) {
      final rawMeasured = result['confidence_measured'];
      return rawMeasured is bool && rawMeasured;
    }

    return !result.containsKey('source') &&
        !result.containsKey('confidence_measured') &&
        source == _AnalysisSource.mobilenet;
  }

  String _disclaimerForSource(
    _AnalysisSource source, {
    required bool hasMeasuredScore,
  }) {
    switch (source) {
      case _AnalysisSource.mobilenet:
        if (hasMeasuredScore) {
          return 'Bu değerler kalibre edilmemiş model puanlarıdır; '
              'kesin doğruluk veya sağlık/besin değeri garantisi değildir. '
              'Model şu anda 25 yemek sınıfıyla sınırlıdır.';
        }
        return 'Bu tahmin 25 yemek sınıfıyla sınırlı yerel model tarafından '
            'üretilmiştir; kesin doğruluk veya sağlık/besin değeri garantisi '
            'değildir.';
      case _AnalysisSource.ollama:
        return 'Yemek adı yerel Ollama modeli tarafından tahmin edilmiştir; '
            'doğrulanmış bir sonuç değildir ve bu model için ölçülmüş bir '
            'güven puanı bulunmamaktadır. Sağlık/besin değeri garantisi değildir.';
      case _AnalysisSource.hybrid:
        if (hasMeasuredScore) {
          return 'Bu sonuç hibrit analizle değerlendirilmiştir. '
              'Gösterilen değer kalibre edilmemiş ham model puanıdır; '
              'kesin doğruluk veya sağlık/besin değeri garantisi değildir.';
        }
        return 'Bu sonuç hibrit analizle tahmin edilmiştir; '
            'doğrulanmış bir sonuç değildir ve bu tahmin için ölçülmüş bir '
            'güven puanı bulunmamaktadır. Sağlık/besin değeri garantisi değildir.';
      case _AnalysisSource.unknown:
        return 'Bu sonuç yapay zekâ tahmini olup kesin doğruluk veya '
            'sağlık/besin değeri garantisi değildir.';
    }
  }

  Widget _buildStatusCard({
    required IconData icon,
    required Color background,
    required Color accent,
    required String title,
    required String message,
  }) {
    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: background,
        borderRadius: BorderRadius.circular(20),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(icon, color: accent),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(title,
                    style: TextStyle(
                        color: accent, fontSize: 17, fontWeight: FontWeight.w800)),
                const SizedBox(height: 6),
                Text(message,
                    style: const TextStyle(color: _ink, fontSize: 13, height: 1.5)),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildAnalysisResult() {
    final result = _analysisResult;
    if (result == null) return const SizedBox.shrink();
    final status = _resolveAnalysisStatus(result);
    final serverMessage = _safeServerText(result['message'], maxLength: 500);

    switch (status) {
      case 'not_food':
        return _buildStatusCard(
          icon: Icons.no_food_outlined,
          background: const Color(0xFFF3E8FF),
          accent: _purple,
          title: 'Yemek algılanmadı',
          message: serverMessage ??
              'Bu fotoğrafta yiyecek veya içecek algılanmadı. '
                  'Lütfen bir yemek fotoğrafı seç.',
        );
      case 'uncertain':
        return _buildStatusCard(
          icon: Icons.help_outline_rounded,
          background: const Color(0xFFFFF9DF),
          accent: const Color(0xFF9A6B00),
          title: 'Sonuç belirsiz',
          message: serverMessage ??
              'Fotoğraftaki yemek güvenilir şekilde belirlenemedi. '
                  'Daha net bir fotoğrafla tekrar dene.',
        );
      case 'error':
        return _buildStatusCard(
          icon: Icons.error_outline_rounded,
          background: const Color(0xFFFFF0EF),
          accent: const Color(0xFF9C2424),
          title: 'Analiz gerçekleştirilemedi',
          message: serverMessage ??
              'Analiz sırasında bir sorun oluştu. Lütfen tekrar dene.',
        );
      case 'placeholder':
        // Status yok ve is_placeholder true: nedeni kesin bilinmiyor.
        return _buildStatusCard(
          icon: Icons.info_outline_rounded,
          background: const Color(0xFFF3E8FF),
          accent: _purple,
          title: 'Sonuç kullanılamıyor',
          message: serverMessage ??
              'Bu analizde gerçek bir yemek tahmini üretilemedi. '
                  'Lütfen tekrar dene.',
        );
      case 'unknown':
        return _buildStatusCard(
          icon: Icons.info_outline_rounded,
          background: const Color(0xFFFFF9DF),
          accent: const Color(0xFF9A6B00),
          title: 'Sonuç kullanılamıyor',
          message: 'Sunucudan tanınmayan bir sonuç durumu alındı. '
              'Lütfen tekrar dene.',
        );
    }

    final validTop3 = _extractValidTop3(result['top3_predictions']);
    final source = _resolveModelSource(
      result,
      hasValidTop3: validTop3.isNotEmpty,
    );
    final hasMeasuredScore = _resolveHasMeasuredScore(result, source);
    final confidence = result['confidence'];
    final title = _resolveFoodTitle(result);

    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: const Color(0xFFEAE4F4)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text('Yapay zekâ tahmini',
              style: TextStyle(color: _ink, fontSize: 17, fontWeight: FontWeight.w800)),
          const SizedBox(height: 10),
          Text(title,
              style: const TextStyle(color: _purple, fontSize: 23, fontWeight: FontWeight.w800)),
          const SizedBox(height: 5),
          if (hasMeasuredScore)
            Text('Model puanı: ${_percent(confidence)}',
                style: const TextStyle(color: _ink, fontWeight: FontWeight.w600))
          else
            const Text('Bu model için ölçülmüş güven puanı sunulmuyor.',
                style: TextStyle(color: _muted, fontWeight: FontWeight.w600)),
          if (validTop3.isNotEmpty) ...[
            const SizedBox(height: 14),
            const Text('İlk üç tahmin',
                style: TextStyle(color: _ink, fontWeight: FontWeight.w700)),
            const SizedBox(height: 8),
            ...validTop3.map((item) {
              return Padding(
                padding: const EdgeInsets.only(bottom: 8),
                child: Row(
                  children: [
                    Expanded(
                      child: Text(item.name,
                          style: const TextStyle(color: _ink)),
                    ),
                    if (hasMeasuredScore)
                      Text(
                        item.confidence != null ? _percent(item.confidence) : '—',
                        style: TextStyle(
                          color: item.confidence != null ? _purple : _muted,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                  ],
                ),
              );
            }),
          ],
          const SizedBox(height: 6),
          Text(
            _disclaimerForSource(source, hasMeasuredScore: hasMeasuredScore),
            style: const TextStyle(color: _muted, fontSize: 12, height: 1.5),
          ),
        ],
      ),
    );
  }


  Future<void> _pickImageFromGallery() async {
    if (_isPickingImage) return;
    setState(() => _isPickingImage = true);

    try {
      final XFile? image = await _imagePicker.pickImage(
        source: ImageSource.gallery,
        maxWidth: 1920,
        imageQuality: 85,
      );
      if (image == null) return;

      final Uint8List bytes = await image.readAsBytes();
      if (!mounted) return;
      setState(() {
        _selectedImageBytes = bytes;
        _selectedImageName = image.name;
        _analysisResult = null;
        _analysisError = null;
      });
    } catch (error) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Fotoğraf seçilemedi. Lütfen tekrar deneyin.')),
      );
    } finally {
      if (mounted) setState(() => _isPickingImage = false);
    }
  }


  @override
  void initState() {
    super.initState();
    _httpClient = widget.httpClient ?? http.Client();
    _ownsHttpClient = widget.httpClient == null;
    _imagePicker = widget.imagePicker ?? ImagePicker();
  }

  @override
  void didUpdateWidget(covariant NutriHomeScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.httpClient != oldWidget.httpClient) {
      if (_ownsHttpClient) {
        _httpClient.close();
      }
      _httpClient = widget.httpClient ?? http.Client();
      _ownsHttpClient = widget.httpClient == null;
    }
    if (widget.imagePicker != oldWidget.imagePicker) {
      _imagePicker = widget.imagePicker ?? ImagePicker();
    }
  }

  @override
  void dispose() {
    if (_ownsHttpClient) {
      _httpClient.close();
    }
    _chatController.dispose();
    _chatScrollController.dispose();
    super.dispose();
  }

  void _scrollChatToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted || !_chatScrollController.hasClients) return;
      _chatScrollController.animateTo(
        _chatScrollController.position.maxScrollExtent,
        duration: const Duration(milliseconds: 250),
        curve: Curves.easeOut,
      );
    });
  }

  Future<void> _sendChatMessage() async {
    final message = _chatController.text.trim();
    if (message.isEmpty || _isSendingChat || message.length > 1000) return;

    // Geçmişi yeni mesajı eklemeden al; API yeni mesajı kendisi ekler.
    final history = _chatMessages
        .map((item) => {'role': item['role']!, 'content': item['content']!})
        .toList();

    setState(() {
      _chatMessages.add({'role': 'user', 'content': message});
      _isSendingChat = true;
      _chatError = null;
      _chatController.clear();
    });
    _scrollChatToBottom();

    try {
      final response = await http
          .post(
            Uri.parse(_chatApiUrl),
            headers: {'Content-Type': 'application/json; charset=utf-8'},
            body: jsonEncode({'message': message, 'history': history}),
          )
          .timeout(const Duration(seconds: 120));

      final decoded = jsonDecode(utf8.decode(response.bodyBytes));
      if (response.statusCode != 200) {
        throw Exception('Sunucu HTTP ${response.statusCode}');
      }
      if (decoded is! Map<String, dynamic> ||
          decoded['reply'] is! String ||
          (decoded['reply'] as String).trim().isEmpty) {
        throw const FormatException('Sohbet sunucusundan geçerli yanıt gelmedi.');
      }

      if (!mounted) return;
      setState(() {
        _chatMessages.add({
          'role': 'assistant',
          'content': (decoded['reply'] as String).trim(),
        });
      });
      _scrollChatToBottom();
    } catch (_) {
      if (!mounted) return;
      setState(() {
        // Başarısız istek sohbet geçmişine dahil edilmesin.
        if (_chatMessages.isNotEmpty &&
            _chatMessages.last['role'] == 'user' &&
            _chatMessages.last['content'] == message) {
          _chatMessages.removeLast();
        }
        _chatController.text = message;
        _chatError = 'Mesaj gönderilemedi. FastAPI ve Ollama açık mı? '
            'Bağlantını kontrol edip yeniden dene.';
      });
    } finally {
      if (mounted) setState(() => _isSendingChat = false);
    }
  }

  Widget _buildChatBubble(Map<String, String> item) {
    final isUser = item['role'] == 'user';
    return Align(
      alignment: isUser ? Alignment.centerRight : Alignment.centerLeft,
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 440),
        child: Container(
          margin: const EdgeInsets.only(bottom: 12),
          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 13),
          decoration: BoxDecoration(
            color: isUser ? _purple : Colors.white,
            borderRadius: BorderRadius.circular(18),
            border: isUser
                ? null
                : Border.all(color: const Color(0xFFEAE4F4)),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                isUser ? 'Sen' : 'NutriAI',
                style: TextStyle(
                  color: isUser ? const Color(0xFFE9D5FF) : _purple,
                  fontSize: 12,
                  fontWeight: FontWeight.w700,
                ),
              ),
              const SizedBox(height: 5),
              SelectableText(
                item['content'] ?? '',
                style: TextStyle(
                  color: isUser ? Colors.white : _ink,
                  fontSize: 14,
                  height: 1.5,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildChatScreen() {
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(20, 18, 20, 12),
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 520),
              child: Row(
                children: [
                  const CircleAvatar(
                    backgroundColor: Color(0xFFF3E8FF),
                    child: Icon(Icons.smart_toy_rounded, color: _purple),
                  ),
                  const SizedBox(width: 12),
                  const Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'NutriAI Asistan',
                          style: TextStyle(
                            color: _ink,
                            fontSize: 21,
                            fontWeight: FontWeight.w800,
                          ),
                        ),
                        Text(
                          'Yerel yapay zekâ · Ollama',
                          style: TextStyle(color: _muted, fontSize: 12),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
        const Divider(height: 1),
        Expanded(
          child: _chatMessages.isEmpty && !_isSendingChat
              ? Center(
                  child: Padding(
                    padding: const EdgeInsets.all(28),
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(maxWidth: 380),
                      child: const Column(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Icon(Icons.chat_bubble_outline_rounded,
                              size: 52, color: _purple),
                          SizedBox(height: 16),
                          Text(
                            'Merhaba! 👋',
                            style: TextStyle(
                              color: _ink,
                              fontSize: 23,
                              fontWeight: FontWeight.w800,
                            ),
                          ),
                          SizedBox(height: 10),
                          Text(
                            'Beslenme ve yemeklerle ilgili merak ettiklerini sor. '
                            'Yanıtlar yapay zekâ tarafından üretilir; '
                            'tıbbi tavsiye yerine geçmez.',
                            textAlign: TextAlign.center,
                            style: TextStyle(color: _muted, height: 1.5),
                          ),
                        ],
                      ),
                    ),
                  ),
                )
              : ListView.builder(
                  controller: _chatScrollController,
                  padding: const EdgeInsets.fromLTRB(20, 18, 20, 16),
                  itemCount: _chatMessages.length + (_isSendingChat ? 1 : 0),
                  itemBuilder: (context, index) {
                    if (index == _chatMessages.length) {
                      return Center(
                        child: ConstrainedBox(
                          constraints: const BoxConstraints(maxWidth: 520),
                          child: const Align(
                            alignment: Alignment.centerLeft,
                            child: Padding(
                              padding: EdgeInsets.symmetric(vertical: 12),
                              child: Row(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  SizedBox(
                                    width: 16,
                                    height: 16,
                                    child: CircularProgressIndicator(strokeWidth: 2),
                                  ),
                                  SizedBox(width: 12),
                                  Text('NutriAI yanıt hazırlıyor...'),
                                ],
                              ),
                            ),
                          ),
                        ),
                      );
                    }
                    return Center(
                      child: ConstrainedBox(
                        constraints: const BoxConstraints(maxWidth: 520),
                        child: _buildChatBubble(_chatMessages[index]),
                      ),
                    );
                  },
                ),
        ),
        if (_chatError != null)
          Padding(
            padding: const EdgeInsets.fromLTRB(20, 4, 20, 6),
            child: Text(
              _chatError!,
              textAlign: TextAlign.center,
              style: const TextStyle(color: Color(0xFF9C2424), fontSize: 12),
            ),
          ),
        Container(
          decoration: const BoxDecoration(
            color: Colors.white,
            border: Border(top: BorderSide(color: Color(0xFFEAE4F4))),
          ),
          padding: const EdgeInsets.fromLTRB(14, 12, 14, 16),
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 520),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.end,
                children: [
                  Expanded(
                    child: TextField(
                      controller: _chatController,
                      onChanged: (_) => setState(() {}),
                      minLines: 1,
                      maxLines: 4,
                      maxLength: 1000,
                      textCapitalization: TextCapitalization.sentences,
                      textInputAction: TextInputAction.send,
                      onSubmitted: (_) => _sendChatMessage(),
                      decoration: InputDecoration(
                        hintText: 'Mesajını yaz...',
                        counterText: '',
                        filled: true,
                        fillColor: _background,
                        contentPadding: const EdgeInsets.symmetric(
                          horizontal: 16,
                          vertical: 12,
                        ),
                        border: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(16),
                          borderSide: BorderSide.none,
                        ),
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  IconButton.filled(
                    tooltip: 'Mesaj gönder',
                    style: IconButton.styleFrom(
                      backgroundColor: _purple,
                      foregroundColor: Colors.white,
                    ),
                    onPressed: _isSendingChat || _chatController.text.trim().isEmpty
                        ? null
                        : _sendChatMessage,
                    icon: const Icon(Icons.send_rounded),
                  ),
                ],
              ),
            ),
          ),
        ),
      ],
    );
  }

  void _openTab(int index) {
    setState(() => _selectedIndex = index);
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: _background,
      body: SafeArea(
        child: _selectedIndex == 0
            ? _buildHome()
            : _selectedIndex == 1
                ? _buildAnalyzeScreen()
                : _selectedIndex == 2
                    ? _buildChatScreen()
                    : _buildComingSoon(context),
      ),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _selectedIndex,
        onDestinationSelected: _openTab,
        destinations: const [
          NavigationDestination(
            icon: Icon(Icons.home_outlined),
            selectedIcon: Icon(Icons.home_rounded),
            label: 'Ana Sayfa',
          ),
          NavigationDestination(
            icon: Icon(Icons.camera_alt_outlined),
            selectedIcon: Icon(Icons.camera_alt_rounded),
            label: 'Analiz',
          ),
          NavigationDestination(
            icon: Icon(Icons.chat_bubble_outline_rounded),
            selectedIcon: Icon(Icons.chat_bubble_rounded),
            label: 'Sohbet',
          ),
          NavigationDestination(
            icon: Icon(Icons.person_outline_rounded),
            selectedIcon: Icon(Icons.person_rounded),
            label: 'Profil',
          ),
        ],
      ),
    );
  }

  Widget _buildHome() {
    return LayoutBuilder(
      builder: (context, constraints) {
        return SingleChildScrollView(
          padding: const EdgeInsets.fromLTRB(20, 20, 20, 28),
          child: Center(
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 520),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  _buildHeader(),
                  const SizedBox(height: 24),
                  _buildHero(),
                  const SizedBox(height: 28),
                  Text(
                    'Keşfet',
                    style: Theme.of(context).textTheme.titleLarge?.copyWith(
                      color: _ink,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                  const SizedBox(height: 12),
                  Row(
                    children: [
                      Expanded(
                        child: _featureCard(
                          icon: Icons.center_focus_strong_rounded,
                          iconColor: _purple,
                          title: 'Yemek Analizi',
                          description: '25 Türk yemeği için AI tahminleri',
                          onTap: () => _openTab(1),
                        ),
                      ),
                      const SizedBox(width: 12),
                      Expanded(
                        child: _featureCard(
                          icon: Icons.forum_outlined,
                          iconColor: const Color(0xFFC08A00),
                          title: 'AI Asistan',
                          description: 'Beslenme sorularına sohbet desteği',
                          onTap: () => _openTab(2),
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 18),
                  Container(
                    padding: const EdgeInsets.all(16),
                    decoration: BoxDecoration(
                      color: Colors.white,
                      borderRadius: BorderRadius.circular(18),
                      border: Border.all(color: const Color(0xFFEAE4F4)),
                    ),
                    child: const Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          'Geliştirme aşamasındayız ✨',
                          style: TextStyle(
                            color: _ink,
                            fontSize: 15,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                        SizedBox(height: 6),
                        Text(
                          'Yemek analizi ve yapay zekâ sohbeti yerel sunucumuz üzerinden test ediliyor.',
                          style: TextStyle(
                            color: _muted,
                            fontSize: 13,
                            height: 1.5,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),
        );
      },
    );
  }

  Widget _buildHeader() {
    return Row(
      children: [
        Container(
          width: 46,
          height: 46,
          decoration: BoxDecoration(
            color: _purple,
            borderRadius: BorderRadius.circular(14),
          ),
          child: const Icon(Icons.restaurant_rounded, color: Colors.white),
        ),
        const SizedBox(width: 12),
        const Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                'NutriAI',
                style: TextStyle(
                  fontSize: 22,
                  fontWeight: FontWeight.w800,
                  color: _ink,
                ),
              ),
              Text(
                'Akıllı beslenme asistanı',
                style: TextStyle(color: _muted, fontSize: 12),
              ),
            ],
          ),
        ),
        IconButton(
          tooltip: 'Profil',
          onPressed: () => _openTab(3),
          icon: const Icon(Icons.account_circle_outlined, color: _purple),
        ),
      ],
    );
  }

  Widget _buildHero() {
    return Container(
      padding: const EdgeInsets.all(22),
      decoration: BoxDecoration(
        gradient: const LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: [_darkPurple, _purple],
        ),
        borderRadius: BorderRadius.circular(24),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const Text(
            'MERHABA! 👋',
            style: TextStyle(
              color: Color(0xFFE9D5FF),
              fontSize: 12,
              fontWeight: FontWeight.w700,
              letterSpacing: 1,
            ),
          ),
          const SizedBox(height: 10),
          const Text(
            'Bugün ne yedin?',
            style: TextStyle(
              color: Colors.white,
              fontSize: 26,
              fontWeight: FontWeight.w800,
            ),
          ),
          const SizedBox(height: 10),
          const Text(
            'Yemeğinin fotoğrafını ekle, yapay zekâ en olası yemekleri tahmin etsin.',
            style: TextStyle(
              color: Color(0xFFF3E8FF),
              fontSize: 14,
              height: 1.5,
            ),
          ),
          const SizedBox(height: 20),
          SizedBox(
            width: double.infinity,
            child: FilledButton.icon(
              onPressed: () => _openTab(1),
              icon: const Icon(Icons.camera_alt_rounded),
              label: const Text('Yemek Analiz Et'),
              style: FilledButton.styleFrom(
                backgroundColor: _yellow,
                foregroundColor: _ink,
                padding: const EdgeInsets.symmetric(vertical: 16),
                textStyle: const TextStyle(fontWeight: FontWeight.w800),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(16),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _featureCard({
    required IconData icon,
    required Color iconColor,
    required String title,
    required String description,
    required VoidCallback onTap,
  }) {
    return Material(
      color: Colors.white,
      borderRadius: BorderRadius.circular(18),
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(18),
        child: Container(
          constraints: const BoxConstraints(minHeight: 160),
          padding: const EdgeInsets.all(15),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(18),
            border: Border.all(color: const Color(0xFFEAE4F4)),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Icon(icon, size: 27, color: iconColor),
              const SizedBox(height: 16),
              Text(
                title,
                style: const TextStyle(
                  color: _ink,
                  fontSize: 15,
                  fontWeight: FontWeight.w700,
                ),
              ),
              const SizedBox(height: 6),
              Text(
                description,
                style: const TextStyle(
                  color: _muted,
                  fontSize: 12,
                  height: 1.4,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildAnalyzeScreen() {
    return SingleChildScrollView(
      padding: const EdgeInsets.fromLTRB(20, 24, 20, 32),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 520),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                children: [
                  IconButton(
                    onPressed: () => _openTab(0),
                    tooltip: 'Ana sayfaya dön',
                    icon: const Icon(Icons.arrow_back_rounded, color: _ink),
                  ),
                  const SizedBox(width: 8),
                  const Expanded(
                    child: Text(
                      'Yemek Analizi',
                      style: TextStyle(
                        fontSize: 23,
                        fontWeight: FontWeight.w800,
                        color: _ink,
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 10),
              const Text(
                'Yemeğinin fotoğrafını seç, ardından yerel yapay zekâ modelimizle analiz et.',
                style: TextStyle(color: _muted, fontSize: 14, height: 1.5),
              ),
              const SizedBox(height: 24),
              Container(
                padding: const EdgeInsets.all(18),
                decoration: BoxDecoration(
                  color: Colors.white,
                  borderRadius: BorderRadius.circular(22),
                  border: Border.all(color: const Color(0xFFEAE4F4)),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    if (_selectedImageBytes == null) ...[
                      Container(
                        height: 220,
                        decoration: BoxDecoration(
                          color: const Color(0xFFF3E8FF),
                          borderRadius: BorderRadius.circular(16),
                        ),
                        child: const Column(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            Icon(
                              Icons.add_photo_alternate_outlined,
                              color: _purple,
                              size: 54,
                            ),
                            SizedBox(height: 12),
                            Text(
                              'Henüz fotoğraf seçilmedi',
                              textAlign: TextAlign.center,
                              style: TextStyle(
                                color: _ink,
                                fontWeight: FontWeight.w700,
                              ),
                            ),
                            SizedBox(height: 6),
                            Text(
                              'Galerinden bir yemek fotoğrafı ekle',
                              textAlign: TextAlign.center,
                              style: TextStyle(color: _muted, fontSize: 12),
                            ),
                          ],
                        ),
                      ),
                    ] else ...[
                      ClipRRect(
                        borderRadius: BorderRadius.circular(16),
                        child: Image.memory(
                          _selectedImageBytes!,
                          height: 260,
                          width: double.infinity,
                          fit: BoxFit.contain,
                        ),
                      ),
                      const SizedBox(height: 10),
                      Text(
                        _selectedImageName ?? 'Seçilen fotoğraf',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        textAlign: TextAlign.center,
                        style: const TextStyle(color: _muted, fontSize: 12),
                      ),
                    ],
                    const SizedBox(height: 18),
                    SizedBox(
                      width: double.infinity,
                      child: FilledButton.icon(
                        onPressed: (_isPickingImage || _isAnalyzing) ? null : _pickImageFromGallery,
                        icon: Icon(
                          _selectedImageBytes == null
                              ? Icons.photo_library_outlined
                              : Icons.autorenew_rounded,
                        ),
                        label: Text(
                          _isPickingImage
                              ? 'Fotoğraf açılıyor...'
                              : _selectedImageBytes == null
                                  ? 'Galeriden Fotoğraf Seç'
                                  : 'Başka Fotoğraf Seç',
                        ),
                        style: FilledButton.styleFrom(
                          backgroundColor: _yellow,
                          foregroundColor: _ink,
                          padding: const EdgeInsets.symmetric(vertical: 16),
                          textStyle: const TextStyle(fontWeight: FontWeight.w800),
                          shape: RoundedRectangleBorder(
                            borderRadius: BorderRadius.circular(14),
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 18),
              if (_selectedImageBytes != null) ...[
                SizedBox(
                  width: double.infinity,
                  child: FilledButton.icon(
                    onPressed: _isAnalyzing ? null : _analyzeSelectedImage,
                    icon: _isAnalyzing
                        ? const SizedBox(
                            width: 18,
                            height: 18,
                            child: CircularProgressIndicator(strokeWidth: 2),
                          )
                        : const Icon(Icons.auto_awesome_rounded),
                    label: Text(_isAnalyzing ? 'Yapay zekâ analiz ediyor...' : 'Yemeği Analiz Et'),
                    style: FilledButton.styleFrom(
                      backgroundColor: _purple,
                      foregroundColor: Colors.white,
                      padding: const EdgeInsets.symmetric(vertical: 16),
                    ),
                  ),
                ),
                const SizedBox(height: 18),
              ],
              if (_analysisError != null) ...[
                Container(
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: const Color(0xFFFFF0EF),
                    borderRadius: BorderRadius.circular(14),
                  ),
                  child: Text(_analysisError!,
                      style: const TextStyle(color: Color(0xFF9C2424), height: 1.5)),
                ),
                const SizedBox(height: 18),
              ],
              if (_analysisResult != null) ...[
                _buildAnalysisResult(),
                const SizedBox(height: 18),
              ],
              Container(
                padding: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  color: const Color(0xFFFFF9DF),
                  borderRadius: BorderRadius.circular(16),
                ),
                child: const Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Icon(Icons.info_outline_rounded, color: Color(0xFF9A6B00)),
                    SizedBox(width: 10),
                    Expanded(
                      child: Text(
                        'Bu deneme yerel bilgisayarında çalışan FastAPI sunucusuna bağlanır. '
                        'Sunucu açık olmalıdır. Sonuçlar yapay zekâ tahminidir.',
                        style: TextStyle(color: _ink, fontSize: 13, height: 1.5),
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildComingSoon(BuildContext context) {
    const titles = ['Ana Sayfa', 'Yemek Analizi', 'AI Asistan', 'Profil'];
    const descriptions = [
      '',
      'Fotoğraf seçme ve yerel FastAPI analiz ekranı hazır.',
      'Yapay zekâ sohbet ekranı hazır.',
      'Profil ve tercihler ekranı sonraki aşamada hazırlanacak.',
    ];
    const icons = [
      Icons.home_rounded,
      Icons.camera_alt_rounded,
      Icons.chat_bubble_rounded,
      Icons.person_rounded,
    ];

    return Center(
      child: Padding(
        padding: const EdgeInsets.all(24),
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 400),
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              CircleAvatar(
                radius: 36,
                backgroundColor: const Color(0xFFF3E8FF),
                child: Icon(icons[_selectedIndex], size: 36, color: _purple),
              ),
              const SizedBox(height: 20),
              Text(
                titles[_selectedIndex],
                textAlign: TextAlign.center,
                style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                  color: _ink,
                  fontWeight: FontWeight.w800,
                ),
              ),
              const SizedBox(height: 12),
              Text(
                descriptions[_selectedIndex],
                textAlign: TextAlign.center,
                style: const TextStyle(color: _muted, height: 1.5),
              ),
              const SizedBox(height: 24),
              OutlinedButton.icon(
                onPressed: () => _openTab(0),
                icon: const Icon(Icons.arrow_back_rounded),
                label: const Text('Ana Sayfaya Dön'),
              ),
            ],
          ),
        ),
      ),
    );
  }
}


/// Kullanıcıya gösterilebilecek güvenli analiz hatası.
class _AnalysisRequestException implements Exception {
  const _AnalysisRequestException(this.message);

  final String message;
}

enum _AnalysisSource { mobilenet, ollama, hybrid, unknown }

class _TopPredictionItem {
  const _TopPredictionItem({
    required this.name,
    required this.confidence,
  });

  final String name;
  final double? confidence;
}
