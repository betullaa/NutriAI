import 'dart:async';
import 'dart:convert';
import 'dart:math';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:http/http.dart' as http;
import 'package:http_parser/http_parser.dart';

import 'app/local_day.dart';
import 'app/nutrition_display.dart';
import 'app/theme.dart';
import 'models/meal_entry.dart';
import 'models/nutrition_models.dart';
import 'models/user_profile.dart';
import 'screens/meal_history_screen.dart';
import 'screens/user_profile_screen.dart';
import 'services/local_meal_repository.dart';
import 'services/local_user_profile_repository.dart';
import 'services/meal_repository.dart';
import 'services/nutrition_api.dart';
import 'services/user_profile_repository.dart';
import 'widgets/daily_goals_summary.dart';
import 'widgets/daily_intake_card.dart';
import 'widgets/meal_save_dialog.dart';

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
    this.profileRepository,
    this.mealRepository,
    this.now = DateTime.now,
  });

  final http.Client? httpClient;
  final ImagePicker? imagePicker;
  final UserProfileRepository? profileRepository;
  final MealRepository? mealRepository;
  final DateTime Function() now;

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
  late final _localProfileRepository = LocalUserProfileRepository();
  UserProfile? _savedProfile;
  late http.Client _httpClient;
  late bool _ownsHttpClient;
  late ImagePicker _imagePicker;
  Uint8List? _selectedImageBytes;
  String? _selectedImageName;
  bool _isPickingImage = false;
  bool _isAnalyzing = false;
  Map<String, dynamic>? _analysisResult;
  String? _analysisError;
  int _analysisRequestId = 0;

  late NutritionApi _nutritionApi;
  NutritionCatalog? _nutritionCatalog;
  bool _isLoadingCatalog = false;
  String? _catalogError;
  int _catalogRequestId = 0;
  _FoodSelectionMode? _foodSelectionMode;
  String _foodSearch = '';
  CatalogFood? _foodCandidate;
  CatalogFood? _confirmedFood;
  NutritionProfile? _selectedNutritionProfile;
  String _portionText = '';
  NutritionCalculationRequest? _approvedNutritionRequest;
  int _calculationRequestId = 0;
  bool _isCalculatingNutrition = false;
  NutritionCalculationResult? _nutritionResult;
  late final _localMealRepository = LocalMealRepository();
  MealRepository get _mealRepository => widget.mealRepository ?? _localMealRepository;
  MealEntry? _mealEntry;
  _MealWriteState? _mealWriteState;
  bool _mealDialogOpen = false;
  int _intakeRevision = 0;
  String? _calculationError;
  String? _catalogRefreshMessage;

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
    if (_isPickingImage || _isAnalyzing || _selectedImageBytes == null) return;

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

    final requestId = ++_analysisRequestId;
    setState(() {
      _isAnalyzing = true;
      _analysisError = null;
      _analysisResult = null;
      _clearFoodSelection();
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
      if (!mounted || requestId != _analysisRequestId) return;
      setState(() => _analysisResult = decoded);
    } on TimeoutException {
      if (!mounted || requestId != _analysisRequestId) return;
      setState(() {
        _analysisError = 'Analiz isteği zaman aşımına uğradı. Sunucu yoğun '
            'olabilir; lütfen biraz sonra tekrar dene.';
      });
    } on _AnalysisRequestException catch (error) {
      if (!mounted || requestId != _analysisRequestId) return;
      setState(() => _analysisError = error.message);
    } on http.ClientException {
      if (!mounted || requestId != _analysisRequestId) return;
      setState(() {
        _analysisError = 'Sunucuya bağlanılamadı. FastAPI sunucusunun açık '
            'olduğunu ve bağlantını kontrol et.';
      });
    } catch (_) {
      if (!mounted || requestId != _analysisRequestId) return;
      setState(() {
        _analysisError =
            'Analiz sırasında beklenmeyen bir hata oluştu. Lütfen tekrar dene.';
      });
    } finally {
      if (mounted && requestId == _analysisRequestId) {
        setState(() => _isAnalyzing = false);
      }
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


  void _closeFoodSelection() {
    _foodSelectionMode = null;
    _foodCandidate = null;
    _foodSearch = '';
  }

  void _clearFoodSelection() {
    _closeFoodSelection();
    _confirmedFood = null;
    _clearPortionDraft();
  }

  void _clearPortionDraft() {
    _selectedNutritionProfile = null;
    _portionText = '';
    _approvedNutritionRequest = null;
    _clearNutritionCalculation();
  }

  void _clearNutritionCalculation() {
    _calculationRequestId++;
    _isCalculatingNutrition = false;
    _nutritionResult = null;
    _clearMealAttempt();
    _calculationError = null;
  }

  NutritionProfile? get _activeNutritionProfile {
    final food = _confirmedFood;
    final profile = _selectedNutritionProfile;
    if (food == null ||
        !food.nutritionAvailable ||
        profile == null ||
        !food.profiles.contains(profile)) {
      return null;
    }
    return profile;
  }

  static final _portionPattern = RegExp(r'^[0-9]+(?:[,.][0-9]+)?$');

  num? get _validatedPortion {
    final text = _portionText.trim();
    if (!_portionPattern.hasMatch(text)) return null;
    final grams = num.tryParse(text.replaceFirst(',', '.'));
    if (grams == null || !grams.isFinite || grams < 0.01 || grams > 10000) {
      return null;
    }
    return grams;
  }

  void _setPortionApproval(bool? confirmed) {
    final profile = _activeNutritionProfile;
    final grams = _validatedPortion;
    setState(() {
      _clearNutritionCalculation();
      _approvedNutritionRequest =
          confirmed == true && profile != null && grams != null
          ? NutritionCalculationRequest(
              profileId: profile.profileId,
              portionG: grams,
              confirmed: true,
            )
          : null;
    });
  }

  NutritionCalculationRequest? get _currentNutritionRequest {
    final request = _approvedNutritionRequest;
    if (request == null ||
        !request.confirmed ||
        request.profileId != _activeNutritionProfile?.profileId ||
        request.portionG != _validatedPortion) {
      return null;
    }
    return request;
  }

  bool get _canCalculateNutrition =>
      !_isCalculatingNutrition &&
      _catalogRefreshMessage == null &&
      _nutritionCatalog != null &&
      _currentNutritionRequest != null;

  Future<void> _calculateNutrition() async {
    final request = _currentNutritionRequest;
    final food = _confirmedFood;
    final catalog = _nutritionCatalog;
    if (!_canCalculateNutrition ||
        request == null ||
        food == null ||
        catalog == null) {
      return;
    }

    final requestId = ++_calculationRequestId;
    bool isCurrent() =>
        mounted &&
        requestId == _calculationRequestId &&
        identical(request, _currentNutritionRequest) &&
        identical(food, _confirmedFood) &&
        identical(catalog, _nutritionCatalog);

    setState(() {
      _isCalculatingNutrition = true;
      _nutritionResult = null;
      _clearMealAttempt();
      _calculationError = null;
    });
    try {
      final result = await _nutritionApi.calculateNutrition(request);
      if (!isCurrent()) return;
      setState(() {
        if (result.catalogVersion != catalog.catalogVersion) {
          _catalogRefreshMessage =
              'Besin kataloğu değişti. Devam etmek için kataloğu yenileyin.';
          _closeFoodSelection();
        } else if (result.foodId != food.foodId) {
          _calculationError = 'Hesaplama yanıtı onaylanan yemekle eşleşmiyor.';
        } else {
          _nutritionResult = result;
        }
      });
    } on NutritionApiException catch (error) {
      if (!isCurrent()) return;
      setState(() {
        if (error.statusCode == 404) {
          _catalogRefreshMessage = error.message;
          _closeFoodSelection();
        } else {
          _calculationError = error.message;
        }
      });
    } finally {
      if (isCurrent()) setState(() => _isCalculatingNutrition = false);
    }
  }

  void _refreshNutritionCatalog() {
    if (_catalogRefreshMessage == null || _isLoadingCatalog) return;
    setState(() {
      _nutritionCatalog = null;
      _catalogRefreshMessage = null;
      _clearFoodSelection();
      _foodSelectionMode = _FoodSelectionMode.manual;
    });
    unawaited(_loadNutritionCatalog());
  }

  Future<void> _loadNutritionCatalog() async {
    if (_nutritionCatalog != null || _isLoadingCatalog) return;
    final requestId = ++_catalogRequestId;
    setState(() {
      _isLoadingCatalog = true;
      _catalogError = null;
    });

    try {
      final catalog = await _nutritionApi.fetchCatalog();
      if (!mounted || requestId != _catalogRequestId) return;
      setState(() => _nutritionCatalog = catalog);
    } on NutritionApiException catch (error) {
      if (!mounted || requestId != _catalogRequestId) return;
      setState(() => _catalogError = error.message);
    } finally {
      if (mounted && requestId == _catalogRequestId) {
        setState(() => _isLoadingCatalog = false);
      }
    }
  }

  void _openFoodSelection(_FoodSelectionMode mode) {
    if (_catalogRefreshMessage != null || _isLoadingCatalog) return;
    setState(() {
      _closeFoodSelection();
      _foodSelectionMode = mode;
    });
    unawaited(_loadNutritionCatalog());
  }

  Set<String> _suggestedFoodClasses() {
    final result = _analysisResult;
    if (result == null ||
        result['status'] != 'predicted' ||
        _resolveAnalysisStatus(result) != 'predicted') {
      return {};
    }
    final source = result['source'];
    if (source != 'mobilenet' && source != 'hybrid') return {};

    final topClasses = <String>{};
    String? firstClass;
    final predictions = result['top3_predictions'];
    if (predictions is List) {
      var visibleCount = 0;
      for (final item in predictions) {
        if (item is! Map || _resolvePredictionItemName(item) == null) continue;
        final className = item['class_name'];
        if (className is String && className.isNotEmpty) {
          topClasses.add(className);
          if (item['rank'] == 1) firstClass = className;
        }
        if (++visibleCount == 3) break;
      }
    }

    // Hibrit yanıtta ana ad serbest Ollama metni de olabilir. Ölçülmüş
    // puan ve yapılandırılmış birinci sınıf birlikte model kökenini doğrular.
    final mainClass = result['food_name'];
    final trustedMain =
        source == 'mobilenet' ||
        (result['confidence_measured'] == true && firstClass == mainClass);
    return {
      if (trustedMain && mainClass is String && mainClass.isNotEmpty) mainClass,
      ...topClasses,
    };
  }

  String _foodSearchKey(String text) =>
      text.replaceAll('I', 'ı').replaceAll('İ', 'i').toLowerCase();

  String _profileAvailability(CatalogFood food) => food.nutritionAvailable
      ? 'Doğrulanmış besin profili mevcut.'
      : 'Bu yemek için henüz doğrulanmış besin profili bulunmuyor.';

  Widget _buildFoodSelection() {
    final mode = _foodSelectionMode;
    final confirmed = _confirmedFood;
    final suggestedClasses = _suggestedFoodClasses();
    final refreshMessage = _catalogRefreshMessage;
    final catalogActionsBlocked = _isLoadingCatalog || refreshMessage != null;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        OutlinedButton.icon(
          onPressed: catalogActionsBlocked || mode == _FoodSelectionMode.manual
              ? null
              : () => _openFoodSelection(_FoodSelectionMode.manual),
          icon: const Icon(Icons.restaurant_menu_rounded),
          label: const Text('Manuel yemek seç'),
        ),
        if (suggestedClasses.isNotEmpty) ...[
          const SizedBox(height: 8),
          OutlinedButton(
            onPressed:
                catalogActionsBlocked || mode == _FoodSelectionMode.suggestions
                ? null
                : () => _openFoodSelection(_FoodSelectionMode.suggestions),
            child: const Text('Yemek önerilerini incele'),
          ),
        ],
        if (refreshMessage != null) ...[
          const SizedBox(height: 8),
          Semantics(liveRegion: true, child: Text(refreshMessage)),
          TextButton(
            onPressed: _refreshNutritionCatalog,
            child: const Text('Besin kataloğunu yenile'),
          ),
        ],
        if (confirmed != null) ...[
          const SizedBox(height: 12),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Onaylanan yemek',
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                  Text(confirmed.nameTr),
                  const Text('Kullanıcı tarafından onaylandı.'),
                  Text(_profileAvailability(confirmed)),
                  TextButton(
                    onPressed:
                        catalogActionsBlocked ||
                            mode == _FoodSelectionMode.manual
                        ? null
                        : () => _openFoodSelection(_FoodSelectionMode.manual),
                    child: const Text('Yemeği değiştir'),
                  ),
                ],
              ),
            ),
          ),
        ],
        if (mode != null) ...[
          const SizedBox(height: 12),
          _buildFoodSelectionPanel(mode, suggestedClasses),
        ],
        if (confirmed != null &&
            confirmed.nutritionAvailable &&
            confirmed.profiles.isNotEmpty) ...[
          const SizedBox(height: 12),
          _buildNutritionProfileForm(confirmed),
        ],
        if (_nutritionResult case final result?) ...[
          const SizedBox(height: 12),
          _buildNutritionResult(result),
        ],
      ],
    );
  }

  Widget _buildNutritionProfileForm(CatalogFood food) {
    final profile = _activeNutritionProfile;
    final grams = _validatedPortion;
    final request = _currentNutritionRequest;
    final catalogIsCurrent = _catalogRefreshMessage == null;

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              'Besin profili',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            DropdownButton<NutritionProfile>(
              key: const ValueKey('nutrition-profile-picker'),
              isExpanded: true,
              value: profile,
              hint: const Text('Besin profili seç'),
              items: [
                for (final option in food.profiles)
                  DropdownMenuItem(
                    value: option,
                    child: Text(
                      option.nameTr,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
              ],
              onChanged: !catalogIsCurrent
                  ? null
                  : (option) {
                      if (option == null ||
                          option == profile ||
                          !(_confirmedFood?.profiles.contains(option) ??
                              false)) {
                        return;
                      }
                      setState(() {
                        _clearPortionDraft();
                        _selectedNutritionProfile = option;
                      });
                    },
            ),
            if (profile != null) ...[
              Text(
                profile.nameTr,
                style: Theme.of(context).textTheme.titleSmall,
              ),
              Text(nutritionScopeLabel(profile.matchScope)),
              Text('Hazırlanış: ${profile.preparation}'),
              Text('Sınırlamalar: ${profile.limitations}'),
              Text('Kaynak: ${profile.source.attribution}'),
              const SizedBox(height: 12),
              const Text(
                'Tüketime hazır yenilebilir porsiyonu gram olarak girin. '
                'Gramajı siz girersiniz, fotoğraftan ölçülmez.',
              ),
              const SizedBox(height: 8),
              TextFormField(
                key: ValueKey('nutrition-portion-${profile.profileId}'),
                initialValue: _portionText,
                enabled: catalogIsCurrent,
                keyboardType: const TextInputType.numberWithOptions(
                  decimal: true,
                ),
                decoration: InputDecoration(
                  labelText: 'Porsiyon ağırlığı (g)',
                  hintText: 'Örnek: 150',
                  helperText:
                      'Ondalık ayırıcı olarak tek virgül veya nokta kullanın. Binlik ayırıcı kullanmayın.',
                  helperMaxLines: 3,
                  errorText: _portionText.trim().isNotEmpty && grams == null
                      ? '0,01 ile 10.000 g arasında geçerli bir sayı girin.'
                      : null,
                  errorMaxLines: 3,
                ),
                onChanged: (value) => setState(() {
                  _portionText = value;
                  _approvedNutritionRequest = null;
                  _clearNutritionCalculation();
                }),
              ),
            ],
            CheckboxListTile(
              contentPadding: EdgeInsets.zero,
              title: const Text(
                'Seçtiğim besin profilini ve gramajı onaylıyorum.',
              ),
              value: request != null,
              onChanged: catalogIsCurrent && profile != null && grams != null
                  ? _setPortionApproval
                  : null,
            ),
            if (catalogIsCurrent && request != null)
              Semantics(
                key: ValueKey('nutrition-ready-${request.profileId}'),
                liveRegion: true,
                child: Text(
                  'Hesaplama için hazır: ${profile!.nameTr} · '
                  '${request.portionG.toString().replaceFirst('.', ',')} g',
                ),
              ),
            const SizedBox(height: 8),
            FilledButton(
              onPressed: _canCalculateNutrition ? _calculateNutrition : null,
              child: const Text('Besinleri Hesapla'),
            ),
            if (_isCalculatingNutrition) ...[
              const SizedBox(height: 8),
              const LinearProgressIndicator(),
              Semantics(
                liveRegion: true,
                child: const Text('Besin değerleri hesaplanıyor…'),
              ),
            ],
            if (_calculationError case final error?)
              Semantics(
                liveRegion: true,
                child: Text(
                  error,
                  style: TextStyle(color: Theme.of(context).colorScheme.error),
                ),
              ),
            if (_calculationError != null && _canCalculateNutrition)
              TextButton(
                onPressed: _calculateNutrition,
                child: const Text('Hesaplamayı tekrar dene'),
              ),
          ],
        ),
      ),
    );
  }

  void _clearMealAttempt() {
    _mealEntry = null;
    _mealWriteState = null;
  }

  bool _canSaveMeal(NutritionCalculationResult result) {
    final request = _currentNutritionRequest;
    return identical(_nutritionResult, result) &&
        !_isCalculatingNutrition &&
        request != null &&
        request.profileId == result.profileId &&
        request.portionG == result.portionG &&
        _confirmedFood?.foodId == result.foodId &&
        _nutritionCatalog?.catalogVersion == result.catalogVersion;
  }

  Future<void> _confirmMeal(
    NutritionCalculationResult result,
    String portion,
  ) async {
    if (_mealDialogOpen ||
        _mealWriteState == _MealWriteState.writing ||
        !_canSaveMeal(result)) {
      return;
    }
    final repository = _mealRepository;
    final requestId = _calculationRequestId;
    final additionalPortion = _mealWriteState == _MealWriteState.saved;
    setState(() => _mealDialogOpen = true);
    final selection = await showDialog<MealSaveSelection>(
      context: context,
      builder: (context) => MealSaveDialog(
        result: result,
        today: widget.now().toLocal(),
        portionLabel: portion,
        nutritionValues: _buildNutritionValues(result.nutrients),
        additionalPortion: additionalPortion,
      ),
    );
    if (!mounted) return;
    setState(() => _mealDialogOpen = false);
    if (selection == null ||
        requestId != _calculationRequestId ||
        !identical(repository, _mealRepository) ||
        !_canSaveMeal(result)) {
      return;
    }
    try {
      final random = Random.secure();
      final entryId = List.generate(
        16,
        (_) => random.nextInt(256).toRadixString(16).padLeft(2, '0'),
      ).join();
      final entry = MealEntry.fromCalculation(
        result: result,
        entryId: entryId,
        recordedAtUtc: widget.now().toUtc(),
        consumedOnLocal: selection.consumedOnLocal,
        mealCategory: selection.category,
      );
      await _writeMeal(result, entry);
    } catch (_) {
      if (mounted && requestId == _calculationRequestId && _canSaveMeal(result)) {
        setState(() {
          _mealEntry = null;
          _mealWriteState = _MealWriteState.failed;
        });
      }
    }
  }

  Future<void> _writeMeal(NutritionCalculationResult result, MealEntry entry) async {
    if (_mealWriteState == _MealWriteState.writing || !_canSaveMeal(result)) return;
    final repository = _mealRepository;
    setState(() {
      _mealEntry = entry;
      _mealWriteState = _MealWriteState.writing;
    });
    bool isCurrent() =>
        mounted && identical(_mealEntry, entry) &&
        identical(repository, _mealRepository) && _canSaveMeal(result);
    try {
      await repository.save(entry);
      if (!mounted || !identical(repository, _mealRepository)) return;
      final refreshIntake = entry.consumedOnLocal == localDayKey(widget.now());
      final showSuccess = isCurrent();
      if (refreshIntake || showSuccess) {
        setState(() {
          if (refreshIntake) _intakeRevision++;
          if (showSuccess) _mealWriteState = _MealWriteState.saved;
        });
      }
    } catch (_) {
      if (isCurrent()) setState(() => _mealWriteState = _MealWriteState.failed);
    }
  }

  Widget _buildNutritionValues(NutritionValues values) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Text('Enerji: ${formatNutrient(values.energyKcal, 'kcal')}'),
      Text('Protein: ${formatNutrient(values.proteinG, 'g')}'),
      Text('Toplam karbonhidrat: ${formatNutrient(values.carbsTotalG, 'g')}'),
      Text('Yağ: ${formatNutrient(values.fatG, 'g')}'),
      Text('Lif: ${formatNutrient(values.fiberG, 'g')}'),
      Text(
        'Kullanılabilir karbonhidrat: ${formatNutrient(values.carbsAvailableG, 'g')}',
      ),
    ],
  );

  Widget _buildNutritionResult(NutritionCalculationResult result) {
    final source = result.source;
    final portion = result.portionG
        .toString()
        .replaceFirst(RegExp(r'\.0$'), '')
        .replaceFirst('.', ',');
    return Card(
      key: const ValueKey('nutrition-calculation-result'),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              'Tahmini besin değerleri',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            Text(result.foodNameTr),
            Text(result.profileNameTr),
            Text('Porsiyon: $portion g'),
            const SizedBox(height: 8),
            _buildNutritionValues(result.nutrients),
            const SizedBox(height: 8),
            Text(result.estimateNote),
            ExpansionTile(
              tilePadding: EdgeInsets.zero,
              title: Text('${result.referenceBasisG} g referans değerleri'),
              expandedCrossAxisAlignment: CrossAxisAlignment.start,
              children: [_buildNutritionValues(result.referenceNutrients)],
            ),
            ExpansionTile(
              tilePadding: EdgeInsets.zero,
              title: const Text('Kaynak ve tarif bilgileri'),
              expandedCrossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(source.attribution),
                Text('Kaynak sürümü: ${source.sourceRelease}'),
                Text('Kaynak kayıt kimliği: ${source.sourceRecordId}'),
                if (source.fnddsFoodCode case final code?)
                  Text('FNDDS kodu: $code'),
                if (source.fdcId case final id?) Text('FDC kimliği: $id'),
                Text('Hazırlanış: ${result.preparation}'),
                Text(nutritionScopeLabel(result.matchScope)),
                Text('Sınırlamalar: ${result.limitations}'),
                Text('Katalog sürümü: ${result.catalogVersion}'),
                SelectableText(source.sourceUrl),
              ],
            ),
            if (_canSaveMeal(result)) ...[
              const SizedBox(height: 8),
              _buildMealSaveAction(result, portion),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildMealSaveAction(NutritionCalculationResult result, String portion) {
    final state = _mealWriteState;
    final entry = _mealEntry;
    final message = switch (state) {
      _MealWriteState.writing => 'Öğün kaydediliyor…',
      _MealWriteState.saved => 'Öğün kaydedildi',
      _MealWriteState.failed => 'Öğün kaydedilemedi. Tekrar deneyin.',
      null => null,
    };
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        if (message != null)
          Semantics(liveRegion: true, child: Text(message)),
        FilledButton.tonal(
          onPressed: _mealDialogOpen || state == _MealWriteState.writing
              ? null
              : state == _MealWriteState.failed && entry != null
              ? () => _writeMeal(result, entry)
              : () => _confirmMeal(result, portion),
          child: Text(switch (state) {
            _MealWriteState.saved => 'Başka porsiyon kaydet',
            _MealWriteState.failed => 'Tekrar dene',
            _ => 'Öğünü kaydet',
          }),
        ),
      ],
    );
  }

  Widget _buildFoodSelectionPanel(
    _FoodSelectionMode mode,
    Set<String> suggestedClasses,
  ) {
    final catalog = _nutritionCatalog;
    final isManual = mode == _FoodSelectionMode.manual;
    final query = _foodSearchKey(_foodSearch.trim());
    final foods = catalog == null
        ? const <CatalogFood>[]
        : isManual
        ? catalog.foods
              .where((food) => _foodSearchKey(food.nameTr).contains(query))
              .toList()
        : [
            for (final code in suggestedClasses)
              ...catalog.foods.where((food) => food.modelClass == code),
          ];
    final candidate = _foodCandidate;

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              isManual ? 'Yemek kataloğu' : 'Yapay zekâ yemek önerileri',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            const SizedBox(height: 8),
            if (_isLoadingCatalog) ...[
              const LinearProgressIndicator(),
              const SizedBox(height: 8),
              Semantics(
                liveRegion: true,
                child: const Text('Yemek kataloğu yükleniyor…'),
              ),
            ] else if (_catalogError case final error?) ...[
              Semantics(liveRegion: true, child: Text(error)),
              TextButton(
                onPressed: _loadNutritionCatalog,
                child: const Text('Kataloğu tekrar dene'),
              ),
            ] else if (catalog != null) ...[
              if (isManual)
                TextFormField(
                  key: const ValueKey('nutrition-food-search'),
                  initialValue: _foodSearch,
                  decoration: const InputDecoration(labelText: 'Yemek ara'),
                  onChanged: (value) => setState(() => _foodSearch = value),
                ),
              if (foods.isEmpty)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 12),
                  child: Text(
                    isManual
                        ? 'Aramanıza uygun yemek bulunamadı.'
                        : 'Katalogda eşleşen öneri bulunamadı. Manuel yemek seçebilirsiniz.',
                  ),
                )
              else
                ConstrainedBox(
                  constraints: const BoxConstraints(maxHeight: 280),
                  child: ListView.builder(
                    primary: false,
                    shrinkWrap: true,
                    itemCount: foods.length,
                    itemBuilder: (context, index) {
                      final food = foods[index];
                      final selected = candidate?.foodId == food.foodId;
                      return ListTile(
                        key: ValueKey('nutrition-food-${food.foodId}'),
                        title: Text(food.nameTr),
                        subtitle: Text(_profileAvailability(food)),
                        selected: selected,
                        trailing: selected ? const Icon(Icons.check) : null,
                        onTap: () => setState(() => _foodCandidate = food),
                      );
                    },
                  ),
                ),
              if (candidate != null) Text('Seçilen yemek: ${candidate.nameTr}'),
              FilledButton(
                onPressed: candidate == null
                    ? null
                    : () => setState(() {
                        _confirmedFood = candidate;
                        _clearPortionDraft();
                        _closeFoodSelection();
                      }),
                child: const Text('Yemeği onayla'),
              ),
            ],
            TextButton(
              onPressed: () => setState(_closeFoodSelection),
              child: const Text('Yemek seçimini iptal et'),
            ),
          ],
        ),
      ),
    );
  }

  Future<void> _pickImageFromGallery() async {
    if (_isPickingImage || _isAnalyzing) return;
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
        _clearFoodSelection();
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
    _nutritionApi = NutritionApi(client: _httpClient);
    _imagePicker = widget.imagePicker ?? ImagePicker();
  }

  @override
  void didUpdateWidget(covariant NutriHomeScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!identical(widget.mealRepository, oldWidget.mealRepository)) {
      _clearMealAttempt();
    }
    if (!identical(widget.profileRepository, oldWidget.profileRepository)) {
      _savedProfile = null;
    }
    if (widget.httpClient != oldWidget.httpClient) {
      if (_ownsHttpClient) {
        _httpClient.close();
      }
      _httpClient = widget.httpClient ?? http.Client();
      _ownsHttpClient = widget.httpClient == null;
      _nutritionApi = NutritionApi(client: _httpClient);
      _catalogRequestId++;
      _nutritionCatalog = null;
      _isLoadingCatalog = false;
      _catalogError = null;
      _catalogRefreshMessage = null;
      _clearFoodSelection();
      _analysisRequestId++;
      _isAnalyzing = false;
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
    final profileRepository =
        widget.profileRepository ?? _localProfileRepository;
    return Scaffold(
      backgroundColor: _background,
      body: SafeArea(
        child: Stack(
          fit: StackFit.expand,
          children: [
            Visibility(
              visible: _selectedIndex == 3,
              maintainState: true,
              child: UserProfileScreen(
                key: ObjectKey(profileRepository),
                repository: profileRepository,
                savedProfile: _savedProfile,
                onSavedProfileChanged: (profile) {
                  setState(() => _savedProfile = profile);
                },
              ),
            ),
            if (_selectedIndex != 3)
              switch (_selectedIndex) {
                0 => _buildHome(),
                1 => _buildAnalyzeScreen(),
                _ => _buildChatScreen(),
              },
          ],
        ),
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
                  if (_savedProfile case final profile?) ...[
                    const SizedBox(height: 16),
                    DailyGoalsSummary(goals: profile.dailyGoals),
                  ],
                  const SizedBox(height: 16),
                  DailyIntakeCard(
                    repository: _mealRepository,
                    now: widget.now,
                    revision: _intakeRevision,
                    onOpenHistory: _openMealHistory,
                  ),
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

  Future<void> _openMealHistory() async {
    final repository = _mealRepository;
    await Navigator.of(context).push<void>(
      MaterialPageRoute<void>(
        builder: (_) => MealHistoryScreen(repository: repository),
      ),
    );
    if (mounted) setState(() => _intakeRevision++);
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
    final name = _savedProfile?.displayName;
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
          Text(
            name == null ? 'MERHABA! 👋' : 'Merhaba, $name! 👋',
            style: const TextStyle(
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
                    onPressed: (_isPickingImage || _isAnalyzing)
                        ? null
                        : _analyzeSelectedImage,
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
              _buildFoodSelection(),
              const SizedBox(height: 18),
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

}

enum _MealWriteState { writing, saved, failed }

/// Kullanıcıya gösterilebilecek güvenli analiz hatası.
class _AnalysisRequestException implements Exception {
  const _AnalysisRequestException(this.message);

  final String message;
}

enum _AnalysisSource { mobilenet, ollama, hybrid, unknown }

enum _FoodSelectionMode { manual, suggestions }

class _TopPredictionItem {
  const _TopPredictionItem({
    required this.name,
    required this.confidence,
  });

  final String name;
  final double? confidence;
}
