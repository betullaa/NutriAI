import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:image_picker/image_picker.dart';

import 'package:nutri_ai/app/theme.dart';
import 'package:nutri_ai/main.dart';

/// Gerçek ve çözümlenebilir 1x1 RGBA PNG baytları.
final Uint8List _validPngBytes = base64Decode(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDw'
  'AEhQGAhKmMIQAAAABJRU5ErkJggg==',
);

/// Galeri çağrısını yakalayıp bellekteki geçerli PNG dosyasını döndüren seçici.
class _FakeImagePicker extends ImagePicker {
  static const String fileName = 'test.png';

  int pickCount = 0;

  @override
  Future<XFile?> pickImage({
    required ImageSource source,
    double? maxWidth,
    double? maxHeight,
    int? imageQuality,
    CameraDevice preferredCameraDevice = CameraDevice.rear,
    bool requestFullMetadata = true,
  }) async {
    pickCount++;
    expect(source, ImageSource.gallery);
    return XFile.fromData(
      _validPngBytes,
      path: fileName,
      name: fileName,
      mimeType: 'image/png',
    );
  }
}

/// Dışarıdan verilen HTTP istemcisinin kapatılıp kapatılmadığını izler.
class _TrackingHttpClient extends http.BaseClient {
  _TrackingHttpClient(this._inner);

  final http.Client _inner;
  int closeCount = 0;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) {
    return _inner.send(request);
  }

  @override
  void close() {
    closeCount++;
    _inner.close();
  }
}

/// Gönderilen multipart isteğin metodunu, adresini, alan adını, dosya adını,
/// MIME türünü ve PNG baytlarını doğrular.
void _verifyAnalyzeMultipartRequest(
  http.BaseRequest request,
  Uint8List bodyBytes,
) {
  expect(request.method, 'POST');
  expect(request.url, Uri.parse('http://127.0.0.1:8000/api/food/analyze'));

  final contentType = request.headers['content-type'] ?? '';
  expect(contentType, startsWith('multipart/form-data; boundary='));

  final wireBody = latin1.decode(bodyBytes);
  expect(wireBody, contains('content-type: image/png\r\n'));
  expect(
    wireBody,
    contains(
      'content-disposition: form-data; name="image"; '
      'filename="test.png"\r\n\r\n',
    ),
  );
  expect(wireBody, contains(latin1.decode(_validPngBytes)));
}

/// JSON yanıt döndüren sahte istemci oluşturur ve gelen isteği doğrular.
MockClient _jsonMockClient(
  Object body, {
  int statusCode = 200,
  void Function()? onRequest,
}) {
  return MockClient((http.Request request) async {
    onRequest?.call();
    _verifyAnalyzeMultipartRequest(request, request.bodyBytes);
    return http.Response.bytes(
      utf8.encode(jsonEncode(body)),
      statusCode,
      headers: {'content-type': 'application/json; charset=utf-8'},
    );
  });
}

/// Düz metin / JSON olmayan yanıt döndüren sahte istemci oluşturur.
MockClient _rawBodyMockClient(
  String rawBody, {
  required int statusCode,
  String contentType = 'text/plain; charset=utf-8',
}) {
  return MockClient((http.Request request) async {
    _verifyAnalyzeMultipartRequest(request, request.bodyBytes);
    return http.Response.bytes(
      utf8.encode(rawBody),
      statusCode,
      headers: {'content-type': contentType},
    );
  });
}

/// Uygulamayı başlatır, Analiz sekmesine geçer, fotoğraf seçer ve analizi tetikler.
Future<void> _selectImageAndStartAnalysis(
  WidgetTester tester, {
  required http.Client httpClient,
}) async {
  final picker = _FakeImagePicker();

  await tester.pumpWidget(
    MaterialApp(
      title: 'NutriAI',
      debugShowCheckedModeBanner: false,
      theme: NutriTheme.lightTheme,
      home: NutriHomeScreen(
        httpClient: httpClient,
        imagePicker: picker,
      ),
    ),
  );

  // Alt çubuktan Analiz sekmesine geç
  final analyzeTab = find.descendant(
    of: find.byType(NavigationBar),
    matching: find.text('Analiz'),
  );
  await tester.tap(analyzeTab);
  await tester.pump();

  // Galeriden fotoğraf seç
  final pickButton = find.widgetWithText(FilledButton, 'Galeriden Fotoğraf Seç');
  await tester.ensureVisible(pickButton);
  await tester.pump();
  await tester.tap(pickButton);
  await tester.pump();

  expect(picker.pickCount, 1);
  expect(find.text('test.png'), findsOneWidget);
  expect(find.byType(Image), findsOneWidget);

  // Yemeği Analiz Et butonuna bas
  final analyzeButton = find.widgetWithText(FilledButton, 'Yemeği Analiz Et');
  await tester.ensureVisible(analyzeButton);
  await tester.pump();
  await tester.tap(analyzeButton);
  await tester.pump();
}

/// Analiz tamamlandıktan sonra butonun tekrar etkin olduğunu doğrular.
void _expectAnalyzeButtonReEnabled(WidgetTester tester) {
  expect(find.text('Yapay zekâ analiz ediyor...'), findsNothing);
  final analyzeButton = find.widgetWithText(FilledButton, 'Yemeği Analiz Et');
  expect(analyzeButton, findsOneWidget);
  expect(tester.widget<FilledButton>(analyzeButton).onPressed, isNotNull);
}

void main() {
  testWidgets('Analiz bağlantı hatasından sonra aynı fotoğrafla tekrar denenir', (tester) async {
    var calls = 0;
    final client = MockClient((http.Request request) async {
      _verifyAnalyzeMultipartRequest(request, request.bodyBytes);
      calls++;
      if (calls == 1) throw http.ClientException('Connection refused', request.url);
      return http.Response.bytes(utf8.encode(jsonEncode({
        'status': 'not_food', 'source': 'ollama', 'message': 'Yemek değil',
      })), 200, headers: {'content-type': 'application/json; charset=utf-8'});
    });
    addTearDown(client.close);
    await _selectImageAndStartAnalysis(tester, httpClient: client);
    await tester.pumpAndSettle();
    expect(find.textContaining('Sunucuya bağlanılamadı.'), findsOneWidget);
    _expectAnalyzeButtonReEnabled(tester);
    final button = find.widgetWithText(FilledButton, 'Yemeği Analiz Et');
    await tester.ensureVisible(button);
    await tester.pumpAndSettle();
    await tester.tap(button);
    await tester.pumpAndSettle();
    expect(calls, 2);
    expect(find.textContaining('Sunucuya bağlanılamadı.'), findsNothing);
    expect(find.text('Yemek değil'), findsOneWidget);
  });

  group('Test altyapısı ve bağımlılık enjeksiyonu', () {
    testWidgets(
      'Test PNG verisi geçerli ve dart:ui codec ile çözümlenebilir olmalıdır',
      (WidgetTester tester) async {
        final dimensions = await tester.runAsync(() async {
          final codec = await ui.instantiateImageCodec(_validPngBytes);
          final frame = await codec.getNextFrame();
          final size = (frame.image.width, frame.image.height);
          frame.image.dispose();
          codec.dispose();
          return size;
        });

        expect(dimensions, (1, 1));
      },
    );

    testWidgets(
      'Dışarıdan verilen HTTP istemcisi dispose sırasında kapatılmaz',
      (WidgetTester tester) async {
        final trackingClient = _TrackingHttpClient(
          _jsonMockClient(<String, dynamic>{
            'status': 'not_food',
            'is_placeholder': true,
            'food_name': 'Tanımlanamadı',
            'display_name': null,
            'confidence': 0.0,
            'energy_score': null,
            'top3_predictions': <dynamic>[],
            'message': 'Model bu görselde yiyecek veya içecek algılamadı.',
          }),
        );

        await _selectImageAndStartAnalysis(
          tester,
          httpClient: trackingClient,
        );
        await tester.pump();
        _expectAnalyzeButtonReEnabled(tester);

        // Ekranı ağaçtan kaldırarak dispose() çağrısını tetikle
        await tester.pumpWidget(const SizedBox.shrink());
        expect(trackingClient.closeCount, 0);

        trackingClient.close();
        expect(trackingClient.closeCount, 1);
      },
    );
  });

  group('Durum (status) ve model yanıtı senaryoları', () {
    testWidgets(
      'MobileNet predicted yanıtında yemek adı, yüzde puan, ilk üç tahmin ve 25 sınıf açıklaması gösterilir',
      (WidgetTester tester) async {
        var requestCount = 0;
        final client = _jsonMockClient(
          <String, dynamic>{
            'status': 'predicted',
            'source': 'mobilenet',
            'confidence_measured': true,
            'is_placeholder': false,
            'food_name': 'yaprak_sarma',
            'display_name': 'Yaprak Sarma',
            'confidence': 0.999,
            'energy_score': 9.7402,
            'top3_predictions': <Map<String, dynamic>>[
              <String, dynamic>{
                'rank': 1,
                'class_name': 'yaprak_sarma',
                'display_name': 'Yaprak Sarma',
                'confidence': 0.999,
              },
              <String, dynamic>{
                'rank': 2,
                'class_name': 'lahmacun',
                'display_name': 'Lahmacun',
                'confidence': 0.0006,
              },
              <String, dynamic>{
                'rank': 3,
                'class_name': 'manti',
                'display_name': 'Mantı',
                'confidence': 0.0003,
              },
            ],
            'calories': null,
            'protein': null,
            'carbs': null,
            'fat': null,
            'fiber': null,
            'message':
                'Yemek adı yerel 25 sınıflı MobileNetV3-Small modeli tarafından tahmin edilmiştir.',
          },
          onRequest: () => requestCount++,
        );

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(requestCount, 1);
        expect(find.text('Yapay zekâ tahmini'), findsOneWidget);
        // Ana başlık ve 1. sıra tahminde toplam iki kez yer alır
        expect(find.text('Yaprak Sarma'), findsNWidgets(2));
        expect(find.text('Model puanı: %99,90'), findsOneWidget);
        expect(
          find.text('Bu model için ölçülmüş güven puanı sunulmuyor.'),
          findsNothing,
        );
        expect(find.text('İlk üç tahmin'), findsOneWidget);
        expect(find.text('Lahmacun'), findsOneWidget);
        expect(find.text('%0,06'), findsOneWidget);
        expect(find.text('Mantı'), findsOneWidget);
        expect(find.text('%0,03'), findsOneWidget);
        expect(
          find.textContaining('Model şu anda 25 yemek sınıfıyla sınırlıdır.'),
          findsOneWidget,
        );
        expect(
          find.textContaining('yerel Ollama modeli tarafından'),
          findsNothing,
        );
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'Ollama predicted yanıtında food_name gösterilir; %0,00 puan, ilk üç tahmin ve 25 sınıf uyarısı gösterilmez',
      (WidgetTester tester) async {
        final client = _jsonMockClient(<String, dynamic>{
          'status': 'predicted',
          'source': 'ollama',
          'confidence_measured': false,
          'is_placeholder': false,
          'food_name': 'Mercimek çorbası',
          'display_name': 'Mercimek çorbası',
          'confidence': 0.0,
          'energy_score': null,
          'top3_predictions': <dynamic>[],
          'calories': null,
          'protein': null,
          'carbs': null,
          'fat': null,
          'fiber': null,
          'message':
              'Yemek adı yerel Ollama modeli tarafından tahmin edilmiştir. '
              'Bu tahmin doğrulanmış bir sonuç değildir. '
              'Bu model için ölçülmüş bir güven puanı sunulmamaktadır.',
        });

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(find.text('Yapay zekâ tahmini'), findsOneWidget);
        expect(find.text('Mercimek çorbası'), findsOneWidget);
        expect(find.text('Bilinmeyen yemek'), findsNothing);
        expect(
          find.text('Bu model için ölçülmüş güven puanı sunulmuyor.'),
          findsOneWidget,
        );
        expect(find.textContaining('%0,00'), findsNothing);
        expect(find.textContaining('Model puanı:'), findsNothing);
        expect(find.text('İlk üç tahmin'), findsNothing);
        expect(
          find.textContaining('25 yemek sınıfıyla sınırlıdır'),
          findsNothing,
        );
        expect(
          find.textContaining(
            'Yemek adı yerel Ollama modeli tarafından tahmin edilmiştir;',
          ),
          findsOneWidget,
        );
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'not_food durumunda Yemek algılanmadı bilgi kartı ve sunucu mesajı gösterilir',
      (WidgetTester tester) async {
        final client = _jsonMockClient(<String, dynamic>{
          'status': 'not_food',
          'source': 'ollama',
          'confidence_measured': false,
          'is_placeholder': true,
          'food_name': 'Tanımlanamadı',
          'display_name': null,
          'confidence': 0.0,
          'energy_score': null,
          'top3_predictions': <dynamic>[],
          'calories': null,
          'protein': null,
          'carbs': null,
          'fat': null,
          'fiber': null,
          'message': 'Model bu görselde yiyecek veya içecek algılamadı.',
        });

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(find.text('Yemek algılanmadı'), findsOneWidget);
        expect(
          find.text('Model bu görselde yiyecek veya içecek algılamadı.'),
          findsOneWidget,
        );
        expect(find.text('Yapay zekâ tahmini'), findsNothing);
        expect(find.text('Tanımlanamadı'), findsNothing);
        expect(find.text('Bilinmeyen yemek'), findsNothing);
        expect(find.textContaining('Model puanı:'), findsNothing);
        expect(find.text('İlk üç tahmin'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'uncertain durumunda Sonuç belirsiz uyarı kartı ve sunucu mesajı gösterilir',
      (WidgetTester tester) async {
        final client = _jsonMockClient(<String, dynamic>{
          'status': 'uncertain',
          'source': 'ollama',
          'confidence_measured': false,
          'is_placeholder': true,
          'food_name': 'Tanımlanamadı',
          'display_name': null,
          'confidence': 0.0,
          'energy_score': null,
          'top3_predictions': <dynamic>[],
          'calories': null,
          'protein': null,
          'carbs': null,
          'fat': null,
          'fiber': null,
          'message': 'Görselin yiyecek veya içecek içerdiği belirlenemedi.',
        });

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(find.text('Sonuç belirsiz'), findsOneWidget);
        expect(
          find.text('Görselin yiyecek veya içecek içerdiği belirlenemedi.'),
          findsOneWidget,
        );
        expect(find.text('Yapay zekâ tahmini'), findsNothing);
        expect(find.text('Tanımlanamadı'), findsNothing);
        expect(find.textContaining('Model puanı:'), findsNothing);
        expect(find.text('İlk üç tahmin'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'error durumunda Analiz gerçekleştirilemedi hata kartı ve sunucu mesajı gösterilir',
      (WidgetTester tester) async {
        const errorMsg =
            "Ollama servisine bağlanılamadı. Lütfen Ollama'nın çalıştığından emin olun.";
        final client = _jsonMockClient(<String, dynamic>{
          'status': 'error',
          'source': null,
          'confidence_measured': false,
          'is_placeholder': true,
          'food_name': 'Tanımlanamadı',
          'display_name': null,
          'confidence': 0.0,
          'energy_score': null,
          'top3_predictions': <dynamic>[],
          'message': errorMsg,
        });

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(find.text('Analiz gerçekleştirilemedi'), findsOneWidget);
        expect(find.text(errorMsg), findsOneWidget);
        expect(find.text('Yapay zekâ tahmini'), findsNothing);
        expect(find.text('Tanımlanamadı'), findsNothing);
        expect(find.textContaining('Model puanı:'), findsNothing);
        expect(find.text('İlk üç tahmin'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'error durumunda boş message geldiğinde güvenli varsayılan açıklama gösterilir',
      (WidgetTester tester) async {
        final client = _jsonMockClient(<String, dynamic>{
          'status': 'error',
          'is_placeholder': true,
          'food_name': 'Tanımlanamadı',
          'display_name': null,
          'confidence': 0.0,
          'energy_score': null,
          'top3_predictions': <dynamic>[],
          'message': '',
        });

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(find.text('Analiz gerçekleştirilemedi'), findsOneWidget);
        expect(
          find.text('Analiz sırasında bir sorun oluştu. Lütfen tekrar dene.'),
          findsOneWidget,
        );
        expect(find.text('Yapay zekâ tahmini'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'Status alanı bulunmayan başarılı eski API yanıtı geriye dönük uyumlu gösterilir',
      (WidgetTester tester) async {
        final client = _jsonMockClient(<String, dynamic>{
          'is_placeholder': false,
          'food_name': 'lahmacun',
          'display_name': 'Lahmacun',
          'confidence': 0.875,
          'energy_score': 8.82,
          'top3_predictions': <Map<String, dynamic>>[
            <String, dynamic>{
              'rank': 1,
              'class_name': 'lahmacun',
              'display_name': 'Lahmacun',
              'confidence': 0.875,
            },
          ],
          'message': 'Eski sürüm başarılı yanıtı.',
        });

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(find.text('Yapay zekâ tahmini'), findsOneWidget);
        expect(find.text('Lahmacun'), findsNWidgets(2));
        expect(find.text('Model puanı: %87,50'), findsOneWidget);
        expect(find.text('İlk üç tahmin'), findsOneWidget);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'Status alanı bulunmayan placeholder yanıt genel bilgilendirme kartı olarak gösterilir',
      (WidgetTester tester) async {
        final client = _jsonMockClient(<String, dynamic>{
          'status': null,
          'is_placeholder': true,
          'food_name': 'Tanımlanamadı',
          'display_name': null,
          'confidence': 0.0,
          'top3_predictions': <dynamic>[],
          'message': 'İskelet yanıt etkin.',
        });

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(find.text('Sonuç kullanılamıyor'), findsOneWidget);
        expect(find.text('İskelet yanıt etkin.'), findsOneWidget);
        expect(find.text('Yapay zekâ tahmini'), findsNothing);
        expect(find.text('Tanımlanamadı'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'Bilinmeyen status değeri başarılı tahmin olarak gösterilmez',
      (WidgetTester tester) async {
        final client = _jsonMockClient(<String, dynamic>{
          'status': 'unexpected_state',
          'is_placeholder': false,
          'food_name': 'baklava',
          'display_name': 'Baklava',
          'confidence': 0.95,
          'energy_score': 7.45,
          'top3_predictions': <Map<String, dynamic>>[
            <String, dynamic>{
              'rank': 1,
              'class_name': 'baklava',
              'display_name': 'Baklava',
              'confidence': 0.95,
            },
          ],
          'message': 'Bilinmeyen durum.',
        });

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(find.text('Sonuç kullanılamıyor'), findsOneWidget);
        expect(
          find.text(
            'Sunucudan tanınmayan bir sonuç durumu alındı. Lütfen tekrar dene.',
          ),
          findsOneWidget,
        );
        expect(find.text('Yapay zekâ tahmini'), findsNothing);
        expect(find.text('Baklava'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'Çelişkili status=predicted ve is_placeholder=true yanıtı başarılı tahmin olarak gösterilmez',
      (WidgetTester tester) async {
        final client = _jsonMockClient(<String, dynamic>{
          'status': 'predicted',
          'is_placeholder': true,
          'food_name': 'baklava',
          'display_name': 'Baklava',
          'confidence': 0.91,
          'energy_score': 4.20,
          'top3_predictions': <dynamic>[],
          'message': '',
        });

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(find.text('Sonuç kullanılamıyor'), findsOneWidget);
        expect(
          find.text(
            'Bu analizde gerçek bir yemek tahmini üretilemedi. Lütfen tekrar dene.',
          ),
          findsOneWidget,
        );
        expect(find.text('Yapay zekâ tahmini'), findsNothing);
        expect(find.text('Baklava'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'Çelişkili status=not_food ve is_placeholder=false yanıtında açık status korunur',
      (WidgetTester tester) async {
        final client = _jsonMockClient(<String, dynamic>{
          'status': 'not_food',
          'is_placeholder': false,
          'food_name': 'Kedi',
          'display_name': 'Kedi',
          'confidence': 0.5,
          'energy_score': null,
          'top3_predictions': <dynamic>[],
          'message': 'Model bu görselde yiyecek veya içecek algılamadı.',
        });

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(find.text('Yemek algılanmadı'), findsOneWidget);
        expect(
          find.text('Model bu görselde yiyecek veya içecek algılamadı.'),
          findsOneWidget,
        );
        expect(find.text('Yapay zekâ tahmini'), findsNothing);
        expect(find.text('Kedi'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );
  });

  group('HTTP, JSON olmayan gövde, bağlantı ve zaman aşımı hataları', () {
    testWidgets(
      'HTTP 422 düz metin detail yanıtında sunucu doğrulama açıklaması gösterilir',
      (WidgetTester tester) async {
        const detail =
            'Desteklenmeyen dosya türü. İzin verilen türler: JPEG, PNG, WebP.';
        final client = _jsonMockClient(
          <String, dynamic>{'detail': detail},
          statusCode: 422,
        );

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(find.text(detail), findsOneWidget);
        expect(find.textContaining('FastAPI sunucusunun açık'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'HTTP 422 liste biçimindeki FastAPI detail yanıtında güvenli genel mesaj gösterilir',
      (WidgetTester tester) async {
        final client = _jsonMockClient(
          <String, dynamic>{
            'detail': <Map<String, dynamic>>[
              <String, dynamic>{
                'loc': <String>['body', 'image'],
                'msg': 'Field required',
                'type': 'missing',
              },
            ],
          },
          statusCode: 422,
        );

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(
          find.text(
            'Fotoğraf sunucu tarafından doğrulanamadı. Lütfen geçerli bir '
            'JPG, PNG veya WebP yemek fotoğrafı seç.',
          ),
          findsOneWidget,
        );
        expect(find.textContaining('Field required'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'HTTP 422 teknik traceback veya dosya yolu içeren detail filtrelenir',
      (WidgetTester tester) async {
        final client = _jsonMockClient(
          <String, dynamic>{
            'detail':
                r'Traceback (most recent call last): File "C:\backend\food.py", line 66',
          },
          statusCode: 422,
        );

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(
          find.text(
            'Fotoğraf sunucu tarafından doğrulanamadı. Lütfen geçerli bir '
            'JPG, PNG veya WebP yemek fotoğrafı seç.',
          ),
          findsOneWidget,
        );
        expect(find.textContaining('Traceback'), findsNothing);
        expect(find.textContaining(r'C:\backend'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'HTTP 500 JSON yanıtında sunucu iç ayrıntısı gizlenir ve güvenli mesaj gösterilir',
      (WidgetTester tester) async {
        final client = _jsonMockClient(
          <String, dynamic>{'detail': 'RuntimeError: CUDA out of memory'},
          statusCode: 500,
        );

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(
          find.text(
            'Sunucuda bir hata oluştu ve analiz tamamlanamadı. '
            'Lütfen biraz sonra tekrar dene.',
          ),
          findsOneWidget,
        );
        expect(find.textContaining('CUDA'), findsNothing);
        expect(find.textContaining('FastAPI sunucusunun açık'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'HTTP 500 JSON olmayan düz metin yanıtında güvenli hata mesajı gösterilir',
      (WidgetTester tester) async {
        final client = _rawBodyMockClient(
          'Internal Server Error',
          statusCode: 500,
        );

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(
          find.text(
            'Sunucuda bir hata oluştu ve analiz tamamlanamadı. '
            'Lütfen biraz sonra tekrar dene.',
          ),
          findsOneWidget,
        );
        expect(find.textContaining('Internal Server Error'), findsNothing);
        expect(find.textContaining('FormatException'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'HTTP 200 JSON olmayan yanıtta beklenmeyen yanıt mesajı gösterilir',
      (WidgetTester tester) async {
        final client = _rawBodyMockClient(
          '<html><body>Gateway cache page</body></html>',
          statusCode: 200,
          contentType: 'text/html; charset=utf-8',
        );

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(
          find.text(
            'Sunucudan beklenmeyen bir yanıt alındı. Lütfen tekrar dene.',
          ),
          findsOneWidget,
        );
        expect(find.text('Yapay zekâ tahmini'), findsNothing);
        expect(find.textContaining('Gateway cache'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'Bağlantı hatasında (ClientException) sunucu bağlantı uyarısı gösterilir',
      (WidgetTester tester) async {
        final client = MockClient((http.Request request) async {
          _verifyAnalyzeMultipartRequest(request, request.bodyBytes);
          throw http.ClientException(
            'Connection refused (errno = 1225)',
            request.url,
          );
        });

        await _selectImageAndStartAnalysis(tester, httpClient: client);
        await tester.pump();

        expect(
          find.text(
            'Sunucuya bağlanılamadı. FastAPI sunucusunun açık '
            'olduğunu ve bağlantını kontrol et.',
          ),
          findsOneWidget,
        );
        expect(find.textContaining('errno'), findsNothing);
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'Zaman aşımı (Aşama 1 - istek gönderimi / yanıt başlığı bekleme) uygun mesaj gösterir',
      (WidgetTester tester) async {
        final neverCompletingHeaders = Completer<http.StreamedResponse>();
        final client = MockClient.streaming(
          (http.BaseRequest request, http.ByteStream bodyStream) async {
            final bytes = await bodyStream.toBytes();
            _verifyAnalyzeMultipartRequest(request, bytes);
            return neverCompletingHeaders.future;
          },
        );

        await _selectImageAndStartAnalysis(tester, httpClient: client);

        // 30. saniyede istek hâlâ sürüyor olmalı
        await tester.pump(const Duration(seconds: 30));
        expect(find.text('Yapay zekâ analiz ediyor...'), findsOneWidget);
        final loadingButton =
            find.widgetWithText(FilledButton, 'Yapay zekâ analiz ediyor...');
        expect(tester.widget<FilledButton>(loadingButton).onPressed, isNull);

        // 60 saniyelik sınır aşıldığında zaman aşımı mesajı gösterilmeli
        await tester.pump(const Duration(seconds: 31));
        await tester.pump();

        expect(
          find.text(
            'Analiz isteği zaman aşımına uğradı. Sunucu yoğun '
            'olabilir; lütfen biraz sonra tekrar dene.',
          ),
          findsOneWidget,
        );
        _expectAnalyzeButtonReEnabled(tester);
      },
    );

    testWidgets(
      'Zaman aşımı (Aşama 2 - yanıt gövdesi akışının okunması) uygun mesaj gösterir',
      (WidgetTester tester) async {
        final bodyController = StreamController<List<int>>();
        addTearDown(bodyController.close);

        final client = MockClient.streaming(
          (http.BaseRequest request, http.ByteStream bodyStream) async {
            final bytes = await bodyStream.toBytes();
            _verifyAnalyzeMultipartRequest(request, bytes);
            bodyController.add(utf8.encode('{"status":'));
            return http.StreamedResponse(bodyController.stream, 200);
          },
        );

        await _selectImageAndStartAnalysis(tester, httpClient: client);

        // Yanıt başlıkları hemen gelse de gövde akışı tamamlanmadığı için 30. sn'de bekliyor olmalı
        await tester.pump(const Duration(seconds: 30));
        expect(find.text('Yapay zekâ analiz ediyor...'), findsOneWidget);

        // 60 saniyelik gövde okuma sınırı aşıldığında zaman aşımı mesajı gösterilmeli
        await tester.pump(const Duration(seconds: 31));
        await tester.pump();

        expect(
          find.text(
            'Analiz isteği zaman aşımına uğradı. Sunucu yoğun '
            'olabilir; lütfen biraz sonra tekrar dene.',
          ),
          findsOneWidget,
        );
        _expectAnalyzeButtonReEnabled(tester);
      },
    );
  });

  group(
    'Yeni API sözleşmesi: source, confidence_measured, top3 doğrulaması ve savunmacı uyumluluk',
    () {
      testWidgets(
        'Açık source=mobilenet ve confidence_measured=true yanıtında top3 boş olsa bile ham puan ve 25 sınıf uyarısı gösterilir',
        (WidgetTester tester) async {
          final client = _jsonMockClient(<String, dynamic>{
            'status': 'predicted',
            'source': 'mobilenet',
            'confidence_measured': true,
            'is_placeholder': false,
            'food_name': 'manti',
            'display_name': 'Mantı',
            'confidence': 0.912,
            'energy_score': null,
            'top3_predictions': <dynamic>[],
            'message': 'MobileNet tahmini.',
          });

          await _selectImageAndStartAnalysis(tester, httpClient: client);
          await tester.pump();

          expect(find.text('Mantı'), findsOneWidget);
          expect(find.text('Model puanı: %91,20'), findsOneWidget);
          expect(find.text('İlk üç tahmin'), findsNothing);
          expect(
            find.textContaining('kalibre edilmemiş model puanlarıdır'),
            findsOneWidget,
          );
          expect(
            find.textContaining('Model şu anda 25 yemek sınıfıyla sınırlıdır.'),
            findsOneWidget,
          );
          _expectAnalyzeButtonReEnabled(tester);
        },
      );

      testWidgets(
        'Açık source=ollama ve confidence_measured=false yanıtında energy_score dolu olsa bile puan gösterilmez',
        (WidgetTester tester) async {
          final client = _jsonMockClient(<String, dynamic>{
            'status': 'predicted',
            'source': 'ollama',
            'confidence_measured': false,
            'is_placeholder': false,
            'food_name': 'Peperonci Pizzası',
            'display_name': 'Peperonci Pizzası',
            'confidence': 0.0,
            'energy_score': 3.5745,
            'top3_predictions': <dynamic>[],
            'message': 'Ollama tahmini.',
          });

          await _selectImageAndStartAnalysis(tester, httpClient: client);
          await tester.pump();

          expect(find.text('Peperonci Pizzası'), findsOneWidget);
          expect(
            find.text('Bu model için ölçülmüş güven puanı sunulmuyor.'),
            findsOneWidget,
          );
          expect(find.textContaining('Model puanı:'), findsNothing);
          expect(find.textContaining('%'), findsNothing);
          expect(
            find.textContaining('yerel Ollama modeli tarafından'),
            findsOneWidget,
          );
          _expectAnalyzeButtonReEnabled(tester);
        },
      );

      testWidgets(
        'Ollama kaynağında çelişkili biçimde confidence_measured=true gelse bile model puanı gösterilmez',
        (WidgetTester tester) async {
          final client = _jsonMockClient(<String, dynamic>{
            'status': 'predicted',
            'source': 'ollama',
            'confidence_measured': true,
            'is_placeholder': false,
            'food_name': 'Menemen',
            'display_name': 'Menemen',
            'confidence': 0.88,
            'energy_score': null,
            'top3_predictions': <Map<String, dynamic>>[
              <String, dynamic>{
                'rank': 1,
                'class_name': 'menemen',
                'display_name': 'Menemen',
                'confidence': 0.88,
              },
            ],
            'message': 'Çelişkili Ollama yanıtı.',
          });

          await _selectImageAndStartAnalysis(tester, httpClient: client);
          await tester.pump();

          expect(
            find.text('Bu model için ölçülmüş güven puanı sunulmuyor.'),
            findsOneWidget,
          );
          expect(find.textContaining('Model puanı:'), findsNothing);
          expect(find.textContaining('%'), findsNothing);
          expect(
            find.textContaining('yerel Ollama modeli tarafından'),
            findsOneWidget,
          );
          _expectAnalyzeButtonReEnabled(tester);
        },
      );

      testWidgets(
        'Hybrid kaynağında confidence_measured=true ve geçerli sayısal confidence varsa ham model puanı gösterilir',
        (WidgetTester tester) async {
          final client = _jsonMockClient(<String, dynamic>{
            'status': 'predicted',
            'source': 'hybrid',
            'confidence_measured': true,
            'is_placeholder': false,
            'food_name': 'yaprak_sarma',
            'display_name': 'Yaprak Sarma',
            'confidence': 0.945,
            'energy_score': 9.12,
            'top3_predictions': <Map<String, dynamic>>[
              <String, dynamic>{
                'rank': 1,
                'class_name': 'yaprak_sarma',
                'display_name': 'Yaprak Sarma',
                'confidence': 0.945,
              },
              <String, dynamic>{
                'rank': 2,
                'class_name': 'biber_dolmasi',
                'display_name': 'Biber Dolması',
                'confidence': 0.035,
              },
            ],
            'message': 'Hibrit uzlaşma sonucu.',
          });

          await _selectImageAndStartAnalysis(tester, httpClient: client);
          await tester.pump();

          expect(find.text('Yaprak Sarma'), findsNWidgets(2));
          expect(find.text('Model puanı: %94,50'), findsOneWidget);
          expect(find.text('Biber Dolması'), findsOneWidget);
          expect(find.text('%3,50'), findsOneWidget);
          expect(
            find.textContaining('hibrit analizle değerlendirilmiştir'),
            findsOneWidget,
          );
          expect(
            find.textContaining('kalibre edilmemiş ham model puanıdır'),
            findsOneWidget,
          );
          expect(
            find.textContaining('25 yemek sınıfıyla sınırlıdır'),
            findsNothing,
          );
          expect(
            find.textContaining('yerel Ollama modeli tarafından'),
            findsNothing,
          );
          _expectAnalyzeButtonReEnabled(tester);
        },
      );

      testWidgets(
        'Hybrid kaynağında confidence_measured=false ve dolu top3_predictions olduğunda hiçbir yüzde puanı gösterilmez',
        (WidgetTester tester) async {
          final client = _jsonMockClient(<String, dynamic>{
            'status': 'predicted',
            'source': 'hybrid',
            'confidence_measured': false,
            'is_placeholder': false,
            'food_name': 'Hamburger',
            'display_name': 'Hamburger',
            'confidence': 0.74,
            'energy_score': 3.57,
            'top3_predictions': <Map<String, dynamic>>[
              <String, dynamic>{
                'rank': 1,
                'class_name': 'kebap',
                'display_name': 'Kebap',
                'confidence': 0.74,
              },
              <String, dynamic>{
                'rank': 2,
                'class_name': 'izmir_kofte',
                'display_name': 'İzmir Köfte',
                'confidence': 0.14,
              },
            ],
            'message': 'Hibrit açık küme tahmini.',
          });

          await _selectImageAndStartAnalysis(tester, httpClient: client);
          await tester.pump();

          expect(find.text('Hamburger'), findsOneWidget);
          expect(
            find.text('Bu model için ölçülmüş güven puanı sunulmuyor.'),
            findsOneWidget,
          );
          expect(find.textContaining('Model puanı:'), findsNothing);
          expect(find.textContaining('%'), findsNothing);
          expect(find.text('Kebap'), findsOneWidget);
          expect(find.text('İzmir Köfte'), findsOneWidget);
          expect(
            find.textContaining('hibrit analizle tahmin edilmiştir'),
            findsOneWidget,
          );
          _expectAnalyzeButtonReEnabled(tester);
        },
      );

      testWidgets(
        'MobileNet kaynağında confidence_measured=false ve dolu top3_predictions olduğunda ana ve top3 puanları gizlenir',
        (WidgetTester tester) async {
          final client = _jsonMockClient(<String, dynamic>{
            'status': 'predicted',
            'source': 'mobilenet',
            'confidence_measured': false,
            'is_placeholder': false,
            'food_name': 'baklava',
            'display_name': 'Baklava',
            'confidence': 0.91,
            'energy_score': 8.40,
            'top3_predictions': <Map<String, dynamic>>[
              <String, dynamic>{
                'rank': 1,
                'class_name': 'baklava',
                'display_name': 'Baklava',
                'confidence': 0.91,
              },
              <String, dynamic>{
                'rank': 2,
                'class_name': 'lokum',
                'display_name': 'Lokum',
                'confidence': 0.05,
              },
            ],
            'message': 'Puan ölçümü kapalı MobileNet yanıtı.',
          });

          await _selectImageAndStartAnalysis(tester, httpClient: client);
          await tester.pump();

          expect(find.text('Baklava'), findsNWidgets(2));
          expect(find.text('Lokum'), findsOneWidget);
          expect(
            find.text('Bu model için ölçülmüş güven puanı sunulmuyor.'),
            findsOneWidget,
          );
          expect(find.textContaining('Model puanı:'), findsNothing);
          expect(find.textContaining('%'), findsNothing);
          expect(
            find.textContaining('25 yemek sınıfıyla sınırlı yerel model'),
            findsOneWidget,
          );
          _expectAnalyzeButtonReEnabled(tester);
        },
      );

      testWidgets(
        'Bilinmeyen source değerinde confidence_measured=true olsa bile nötr açıklama kullanılır ve güven puanı gösterilmez',
        (WidgetTester tester) async {
          final client = _jsonMockClient(<String, dynamic>{
            'status': 'predicted',
            'source': 'unknown_future_model',
            'confidence_measured': true,
            'is_placeholder': false,
            'food_name': 'kisir',
            'display_name': 'Kısır',
            'confidence': 0.93,
            'energy_score': 9.10,
            'top3_predictions': <Map<String, dynamic>>[
              <String, dynamic>{
                'rank': 1,
                'class_name': 'kisir',
                'display_name': 'Kısır',
                'confidence': 0.93,
              },
            ],
            'message': 'Bilinmeyen model kaynağı.',
          });

          await _selectImageAndStartAnalysis(tester, httpClient: client);
          await tester.pump();

          expect(find.text('Kısır'), findsNWidgets(2));
          expect(
            find.text('Bu model için ölçülmüş güven puanı sunulmuyor.'),
            findsOneWidget,
          );
          expect(find.textContaining('Model puanı:'), findsNothing);
          expect(find.textContaining('%'), findsNothing);
          expect(
            find.text(
              'Bu sonuç yapay zekâ tahmini olup kesin doğruluk veya '
              'sağlık/besin değeri garantisi değildir.',
            ),
            findsOneWidget,
          );
          expect(find.textContaining('25 yemek sınıfıyla'), findsNothing);
          expect(find.textContaining('Ollama'), findsNothing);
          expect(find.textContaining('hibrit'), findsNothing);
          _expectAnalyzeButtonReEnabled(tester);
        },
      );

      final brokenSourceCases = <Map<String, dynamic>>[
        <String, dynamic>{
          'label': 'source=null',
          'payload': <String, dynamic>{
            'status': 'predicted',
            'source': null,
            'confidence_measured': true,
            'is_placeholder': false,
            'food_name': 'simit',
            'display_name': 'Simit',
            'confidence': 0.96,
            'energy_score': 9.5,
            'top3_predictions': <Map<String, dynamic>>[
              <String, dynamic>{
                'rank': 1,
                'class_name': 'simit',
                'display_name': 'Simit',
                'confidence': 0.96,
              },
            ],
          },
        },
        <String, dynamic>{
          'label': 'source=123 (yanlış tip)',
          'payload': <String, dynamic>{
            'status': 'predicted',
            'source': 123,
            'confidence_measured': true,
            'is_placeholder': false,
            'food_name': 'simit',
            'display_name': 'Simit',
            'confidence': 0.96,
            'energy_score': 9.5,
            'top3_predictions': <Map<String, dynamic>>[
              <String, dynamic>{
                'rank': 1,
                'class_name': 'simit',
                'display_name': 'Simit',
                'confidence': 0.96,
              },
            ],
          },
        },
        <String, dynamic>{
          'label': 'source eksik ama confidence_measured mevcut',
          'payload': <String, dynamic>{
            'status': 'predicted',
            'confidence_measured': true,
            'is_placeholder': false,
            'food_name': 'simit',
            'display_name': 'Simit',
            'confidence': 0.96,
            'energy_score': 9.5,
            'top3_predictions': <Map<String, dynamic>>[
              <String, dynamic>{
                'rank': 1,
                'class_name': 'simit',
                'display_name': 'Simit',
                'confidence': 0.96,
              },
            ],
          },
        },
      ];

      for (final testCase in brokenSourceCases) {
        testWidgets(
          'Yeni sözleşmede (${testCase['label']}) eski API gibi yorumlanmaz; nötr açıklama ve puansız görünüm kullanılır',
          (WidgetTester tester) async {
            final client = _jsonMockClient(
              testCase['payload'] as Map<String, dynamic>,
            );
            await _selectImageAndStartAnalysis(tester, httpClient: client);
            await tester.pump();

            expect(
              find.text('Bu model için ölçülmüş güven puanı sunulmuyor.'),
              findsOneWidget,
            );
            expect(find.textContaining('%'), findsNothing);
            expect(
              find.text(
                'Bu sonuç yapay zekâ tahmini olup kesin doğruluk veya '
                'sağlık/besin değeri garantisi değildir.',
              ),
              findsOneWidget,
            );
            _expectAnalyzeButtonReEnabled(tester);
          },
        );
      }

      final invalidMeasuredCases = <Map<String, dynamic>>[
        <String, dynamic>{'label': 'null', 'value': null},
        <String, dynamic>{'label': 'string "true"', 'value': 'true'},
        <String, dynamic>{'label': 'int 1', 'value': 1},
        <String, dynamic>{'label': 'liste [true]', 'value': <bool>[true]},
      ];

      for (final entry in invalidMeasuredCases) {
        testWidgets(
          'confidence_measured alanı (${entry['label']}) olduğunda puan gösterilmez',
          (WidgetTester tester) async {
            final client = _jsonMockClient(<String, dynamic>{
              'status': 'predicted',
              'source': 'mobilenet',
              'confidence_measured': entry['value'],
              'is_placeholder': false,
              'food_name': 'hamsi',
              'display_name': 'Hamsi',
              'confidence': 0.89,
              'energy_score': 8.9,
              'top3_predictions': <Map<String, dynamic>>[
                <String, dynamic>{
                  'rank': 1,
                  'class_name': 'hamsi',
                  'display_name': 'Hamsi',
                  'confidence': 0.89,
                },
              ],
            });

            await _selectImageAndStartAnalysis(tester, httpClient: client);
            await tester.pump();

            expect(
              find.text('Bu model için ölçülmüş güven puanı sunulmuyor.'),
              findsOneWidget,
            );
            expect(find.textContaining('%'), findsNothing);
            _expectAnalyzeButtonReEnabled(tester);
          },
        );
      }

      for (final explicitSource in const <String>['mobilenet', 'hybrid']) {
        testWidgets(
          'source=$explicitSource mevcutken confidence_measured alanı eksikse puan gösterilmez',
          (WidgetTester tester) async {
            final client = _jsonMockClient(<String, dynamic>{
              'status': 'predicted',
              'source': explicitSource,
              'is_placeholder': false,
              'food_name': 'lahmacun',
              'display_name': 'Lahmacun',
              'confidence': 0.95,
              'energy_score': 8.9,
              'top3_predictions': <Map<String, dynamic>>[
                <String, dynamic>{
                  'rank': 1,
                  'class_name': 'lahmacun',
                  'display_name': 'Lahmacun',
                  'confidence': 0.95,
                },
              ],
            });

            await _selectImageAndStartAnalysis(tester, httpClient: client);
            await tester.pump();

            expect(find.text('Lahmacun'), findsNWidgets(2));
            expect(
              find.text('Bu model için ölçülmüş güven puanı sunulmuyor.'),
              findsOneWidget,
            );
            expect(find.textContaining('Model puanı:'), findsNothing);
            expect(find.textContaining('%'), findsNothing);
            _expectAnalyzeButtonReEnabled(tester);
          },
        );
      }

      final invalidConfidenceCases = <Map<String, dynamic>>[
        <String, dynamic>{'label': '0.0', 'value': 0.0},
        <String, dynamic>{'label': '-0.25', 'value': -0.25},
        <String, dynamic>{'label': '1.5', 'value': 1.5},
        <String, dynamic>{'label': 'string "0.92"', 'value': '0.92'},
        <String, dynamic>{'label': 'null', 'value': null},
      ];

      for (final entry in invalidConfidenceCases) {
        testWidgets(
          'Geçersiz confidence değeri (${entry['label']}) güvenle ele alınır ve yüzde puan basılmaz',
          (WidgetTester tester) async {
            final client = _jsonMockClient(<String, dynamic>{
              'status': 'predicted',
              'source': 'mobilenet',
              'confidence_measured': true,
              'is_placeholder': false,
              'food_name': 'gozleme',
              'display_name': 'Gözleme',
              'confidence': entry['value'],
              'energy_score': 8.1,
              'top3_predictions': <dynamic>[],
            });

            await _selectImageAndStartAnalysis(tester, httpClient: client);
            await tester.pump();

            expect(find.text('Gözleme'), findsOneWidget);
            expect(
              find.text('Bu model için ölçülmüş güven puanı sunulmuyor.'),
              findsOneWidget,
            );
            expect(find.textContaining('%'), findsNothing);
            _expectAnalyzeButtonReEnabled(tester);
          },
        );
      }

      for (final nonStandardToken in <String>['NaN', 'Infinity']) {
        testWidgets(
          'Standart dışı $nonStandardToken içeren JSON yanıtı çökmeden güvenle reddedilir',
          (WidgetTester tester) async {
            final rawClient = _rawBodyMockClient(
              '{"status":"predicted","source":"mobilenet",'
              '"confidence_measured":true,"food_name":"gozleme",'
              '"confidence":$nonStandardToken}',
              statusCode: 200,
              contentType: 'application/json; charset=utf-8',
            );

            await _selectImageAndStartAnalysis(tester, httpClient: rawClient);
            await tester.pump();

            expect(
              find.text(
                'Sunucudan beklenmeyen bir yanıt alındı. Lütfen tekrar dene.',
              ),
              findsOneWidget,
            );
            expect(find.textContaining('NaN'), findsNothing);
            expect(find.textContaining('Infinity'), findsNothing);
            _expectAnalyzeButtonReEnabled(tester);
          },
        );
      }

      testWidgets(
        'top3_predictions öğelerinde class_name yedeği çalışır, geçersiz isimler elenir, bozuk puanlar % olmaz ve en fazla 3 öğe gösterilir',
        (WidgetTester tester) async {
          final client = _jsonMockClient(<String, dynamic>{
            'status': 'predicted',
            'source': 'mobilenet',
            'confidence_measured': true,
            'is_placeholder': false,
            'food_name': 'kuru_fasulye',
            'display_name': 'Kuru Fasulye',
            'confidence': 0.72,
            'energy_score': 8.6,
            'top3_predictions': <dynamic>[
              null,
              42,
              // Geçersiz isimler: elenmeli
              <String, dynamic>{
                'display_name': '   ',
                'class_name': '',
                'confidence': 0.50,
              },
              <String, dynamic>{
                'display_name': 'Tanımlanamadı',
                'class_name': 'Tanımlanamadı',
                'confidence': 0.40,
              },
              // 1. geçerli öğe: display_name null -> class_name yedeği kullanılmalı
              <String, dynamic>{
                'display_name': null,
                'class_name': 'kuru_fasulye',
                'confidence': 0.72,
              },
              // 2. geçerli öğe: puan > 1 -> yüzdeye dönüştürülmemeli ('—')
              <String, dynamic>{
                'display_name': 'Pirinç Pilavı',
                'class_name': 'pirinc_pilavi',
                'confidence': 1.45,
              },
              // 3. geçerli öğe: puan yanlış tipte -> yüzdeye dönüştürülmemeli ('—')
              <String, dynamic>{
                'display_name': 'Cacık',
                'class_name': 'cacik',
                'confidence': 'gecersiz',
              },
              // 4. geçerli öğe: en fazla 3 öğe sınırı nedeniyle gösterilmemeli
              <String, dynamic>{
                'display_name': 'Simit',
                'class_name': 'simit',
                'confidence': 0.05,
              },
            ],
            'message': 'Top3 filtreleme testi.',
          });

          await _selectImageAndStartAnalysis(tester, httpClient: client);
          await tester.pump();

          expect(find.text('İlk üç tahmin'), findsOneWidget);
          expect(find.text('kuru_fasulye'), findsOneWidget);
          expect(find.text('Model puanı: %72,00'), findsOneWidget);
          expect(find.text('%72,00'), findsOneWidget);
          expect(find.text('Pirinç Pilavı'), findsOneWidget);
          expect(find.text('Cacık'), findsOneWidget);
          // Bozuk puanlı iki öğe '—' olarak gösterilir; %145,00 veya %50,00 oluşmaz
          expect(find.text('—'), findsNWidgets(2));
          expect(find.textContaining('%145'), findsNothing);
          expect(find.textContaining('%50'), findsNothing);
          expect(find.textContaining('%40'), findsNothing);
          // 4. geçerli öğe sınır dışı kalmalı
          expect(find.text('Simit'), findsNothing);
          expect(find.text('Tanımlanamadı'), findsNothing);
          _expectAnalyzeButtonReEnabled(tester);
        },
      );

      final invalidTop3Cases = <Map<String, dynamic>>[
        <String, dynamic>{
          'label': 'string yanlış tip',
          'value': 'gecersiz_string',
        },
        <String, dynamic>{
          'label': 'int yanlış tip',
          'value': 99,
        },
        <String, dynamic>{
          'label': 'tümü geçersiz öğelerden oluşan liste',
          'value': <dynamic>[
            null,
            'metin',
            <String, dynamic>{'display_name': '', 'confidence': 0.8},
            <String, dynamic>{
              'display_name': null,
              'class_name': '   ',
              'confidence': 0.5,
            },
          ],
        },
      ];

      for (final entry in invalidTop3Cases) {
        testWidgets(
          'top3_predictions (${entry['label']}) olduğunda İlk üç tahmin başlığı tamamen gizlenir',
          (WidgetTester tester) async {
            final client = _jsonMockClient(<String, dynamic>{
              'status': 'predicted',
              'source': 'mobilenet',
              'confidence_measured': true,
              'is_placeholder': false,
              'food_name': 'borek',
              'display_name': 'Börek',
              'confidence': 0.83,
              'energy_score': 7.9,
              'top3_predictions': entry['value'],
            });

            await _selectImageAndStartAnalysis(tester, httpClient: client);
            await tester.pump();

            expect(find.text('Börek'), findsOneWidget);
            expect(find.text('Model puanı: %83,00'), findsOneWidget);
            expect(find.text('İlk üç tahmin'), findsNothing);
            _expectAnalyzeButtonReEnabled(tester);
          },
        );
      }

      testWidgets(
        'Eski API Ollama yanıtında (source ve confidence_measured yok, display_name null) geriye dönük uyumluluk korunur',
        (WidgetTester tester) async {
          final client = _jsonMockClient(<String, dynamic>{
            'status': 'predicted',
            'is_placeholder': false,
            'food_name': 'Yayla çorbası',
            'display_name': null,
            'confidence': 0.0,
            'energy_score': null,
            'top3_predictions': <dynamic>[],
            'message': 'Eski Ollama yanıtı.',
          });

          await _selectImageAndStartAnalysis(tester, httpClient: client);
          await tester.pump();

          expect(find.text('Yayla çorbası'), findsOneWidget);
          expect(
            find.text('Bu model için ölçülmüş güven puanı sunulmuyor.'),
            findsOneWidget,
          );
          expect(find.textContaining('%'), findsNothing);
          expect(
            find.textContaining('yerel Ollama modeli tarafından'),
            findsOneWidget,
          );
          _expectAnalyzeButtonReEnabled(tester);
        },
      );

      testWidgets(
        'Eski API yanıtında matematiksel olarak geçerli negatif LogSumExp energy_score değeri reddedilmez',
        (WidgetTester tester) async {
          final client = _jsonMockClient(<String, dynamic>{
            'status': 'predicted',
            'is_placeholder': false,
            'food_name': 'enginar',
            'display_name': 'Enginar',
            'confidence': 0.84,
            'energy_score': -1.78,
            'top3_predictions': <Map<String, dynamic>>[
              <String, dynamic>{
                'rank': 1,
                'class_name': 'enginar',
                'display_name': 'Enginar',
                'confidence': 0.84,
              },
            ],
            'message': 'Negatif LogSumExp eski API uyumluluk testi.',
          });

          await _selectImageAndStartAnalysis(tester, httpClient: client);
          await tester.pump();

          expect(find.text('Enginar'), findsNWidgets(2));
          expect(find.text('Model puanı: %84,00'), findsOneWidget);
          expect(find.text('İlk üç tahmin'), findsOneWidget);
          expect(
            find.textContaining('Model şu anda 25 yemek sınıfıyla sınırlıdır.'),
            findsOneWidget,
          );
          _expectAnalyzeButtonReEnabled(tester);
        },
      );

      final nonPredictedStatuses = <Map<String, String>>[
        <String, String>{
          'status': 'not_food',
          'expectedTitle': 'Yemek algılanmadı',
        },
        <String, String>{
          'status': 'uncertain',
          'expectedTitle': 'Sonuç belirsiz',
        },
        <String, String>{
          'status': 'error',
          'expectedTitle': 'Analiz gerçekleştirilemedi',
        },
      ];

      for (final entry in nonPredictedStatuses) {
        testWidgets(
          '${entry['status']} durumunda yanıtta dolu yemek adı, puan ve top3 bulunsa bile sızıntı olmaz',
          (WidgetTester tester) async {
            final client = _jsonMockClient(<String, dynamic>{
              'status': entry['status'],
              'source': 'mobilenet',
              'confidence_measured': true,
              'is_placeholder': true,
              'food_name': 'lahmacun',
              'display_name': 'Lahmacun',
              'confidence': 0.97,
              'energy_score': 9.8,
              'top3_predictions': <Map<String, dynamic>>[
                <String, dynamic>{
                  'rank': 1,
                  'class_name': 'lahmacun',
                  'display_name': 'Lahmacun',
                  'confidence': 0.97,
                },
              ],
              'message': 'Durum kartı sızıntı testi.',
            });

            await _selectImageAndStartAnalysis(tester, httpClient: client);
            await tester.pump();

            expect(find.text(entry['expectedTitle']!), findsOneWidget);
            expect(find.text('Yapay zekâ tahmini'), findsNothing);
            expect(find.text('Lahmacun'), findsNothing);
            expect(find.text('İlk üç tahmin'), findsNothing);
            expect(find.textContaining('Model puanı:'), findsNothing);
            expect(find.textContaining('%97'), findsNothing);
            _expectAnalyzeButtonReEnabled(tester);
          },
        );
      }
    },
  );
}
