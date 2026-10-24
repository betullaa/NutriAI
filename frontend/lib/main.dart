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
  const NutriHomeScreen({super.key});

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
  final ImagePicker _imagePicker = ImagePicker();
  Uint8List? _selectedImageBytes;
  String? _selectedImageName;
  bool _isPickingImage = false;
  bool _isAnalyzing = false;
  Map<String, dynamic>? _analysisResult;
  String? _analysisError;

  // Yerel Chrome denemesi için: telefon/emülatör bağlantısı daha sonra ayarlanacak.
  static const String _apiUrl = 'http://127.0.0.1:8000/api/food/analyze';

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

      final streamed = await request.send().timeout(const Duration(seconds: 60));
      final response = await http.Response.fromStream(streamed);
      final dynamic decoded = jsonDecode(utf8.decode(response.bodyBytes));

      if (response.statusCode != 200) {
        final detail = decoded is Map ? decoded['detail'] : null;
        throw Exception('Sunucu HTTP ${response.statusCode}: ${detail ?? 'İstek başarısız.'}');
      }
      if (decoded is! Map<String, dynamic>) {
        throw const FormatException('Sunucudan beklenmeyen yanıt alındı.');
      }
      if (!mounted) return;
      setState(() => _analysisResult = decoded);
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _analysisError = 'Analiz yapılamadı. FastAPI sunucusunun açık '
            'olduğunu kontrol et. Ayrıntı: $error';
      });
    } finally {
      if (mounted) setState(() => _isAnalyzing = false);
    }
  }

  String _percent(dynamic raw) {
    if (raw is! num) return '—';
    return '%${(raw * 100).toStringAsFixed(2).replaceAll('.', ',')}';
  }

  Widget _buildAnalysisResult() {
    final result = _analysisResult;
    if (result == null) return const SizedBox.shrink();
    final placeholder = result['is_placeholder'] == true;
    final predictions = result['top3_predictions'];
    final title = result['display_name']?.toString() ?? 'Bilinmeyen yemek';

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
          if (placeholder)
            const Text('Model yanıtı henüz gerçek tahmin içermiyor.',
                style: TextStyle(color: _muted))
          else ...[
            Text(title,
                style: const TextStyle(color: _purple, fontSize: 23, fontWeight: FontWeight.w800)),
            const SizedBox(height: 5),
            Text('Model puanı: ${_percent(result['confidence'])}',
                style: const TextStyle(color: _ink, fontWeight: FontWeight.w600)),
            const SizedBox(height: 14),
            const Text('İlk üç tahmin',
                style: TextStyle(color: _ink, fontWeight: FontWeight.w700)),
            const SizedBox(height: 8),
            if (predictions is List)
              ...predictions.map((item) {
                if (item is! Map) return const SizedBox.shrink();
                return Padding(
                  padding: const EdgeInsets.only(bottom: 8),
                  child: Row(
                    children: [
                      Expanded(child: Text(item['display_name']?.toString() ?? '—',
                          style: const TextStyle(color: _ink))),
                      Text(_percent(item['confidence']),
                          style: const TextStyle(color: _purple, fontWeight: FontWeight.w700)),
                    ],
                  ),
                );
              }),
            const SizedBox(height: 6),
            const Text(
              'Bu değerler kalibre edilmemiş model puanlarıdır; '
              'kesin doğruluk veya sağlık/besin değeri garantisi değildir. '
              'Model şu anda 25 yemek sınıfıyla sınırlıdır.',
              style: TextStyle(color: _muted, fontSize: 12, height: 1.5),
            ),
          ],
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
                          'Yemek tanıma modelimiz hazır. Yerel API üzerinden fotoğraf analizi test ediliyor; sohbet bağlantısı sonraki aşamada.',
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
      'Yapay zekâ sohbet ekranı henüz Flutter uygulamasına bağlanmadı.',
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
