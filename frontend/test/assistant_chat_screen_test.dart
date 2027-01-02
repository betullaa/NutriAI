import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:nutri_ai/app/chat_limits.dart';
import 'package:nutri_ai/app/theme.dart';
import 'package:nutri_ai/main.dart';
import 'package:nutri_ai/screens/assistant_chat_screen.dart';

const _example = 'Besin etiketi nasıl okunur?';
final _composer = find.byKey(const ValueKey('chat-composer'));
final _send = find.byKey(const ValueKey('chat-send'));

Future<void> _open(WidgetTester tester) async {
  await tester.pumpWidget(
    MaterialApp(
      theme: NutriTheme.lightTheme,
      locale: NutriApp.locale,
      supportedLocales: NutriApp.supportedLocales,
      localizationsDelegates: NutriApp.localizationDelegates,
      home: const NutriHomeScreen(),
    ),
  );
  await _tab(tester, 'Sohbet');
}

Future<void> _tab(WidgetTester tester, String label) async {
  await tester.tap(
    find.descendant(of: find.byType(NavigationBar), matching: find.text(label)),
  );
  await tester.pumpAndSettle();
}

http.Response _reply(String text) =>
    http.Response.bytes(utf8.encode(jsonEncode({'reply': text})), 200);

void main() {
  testWidgets('temizleme iptali mesajı ve taslağı korur', (tester) async {
    await http.runWithClient(() async {
      await _open(tester);
      await tester.enterText(_composer, 'İlk soru');
      await tester.pump();
      await tester.tap(_send);
      await tester.pumpAndSettle();
      await tester.enterText(_composer, 'Taslak');
      await tester.pump();
      await tester.tap(find.byTooltip('Sohbeti temizle'));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Vazgeç'));
      await tester.pumpAndSettle();
      expect(find.text('İlk soru'), findsOneWidget);
      expect(find.text('Örnek yanıt'), findsOneWidget);
      expect(find.text('Taslak'), findsOneWidget);
    }, () => MockClient((_) async => _reply('Örnek yanıt')));
  });

  testWidgets('temizleme bekleyen yanıtı dışlar ve yeni geçmiş boştur', (
    tester,
  ) async {
    final old = Completer<http.Response>();
    final next = Completer<http.Response>();
    final requests = <Map<String, dynamic>>[];
    await http.runWithClient(
      () async {
        await _open(tester);
        await tester.enterText(_composer, 'Eski soru');
        await tester.pump();
        await tester.tap(_send);
        await tester.pump();
        await tester.enterText(_composer, 'Eski taslak');
        await tester.pump();
        await tester.tap(find.byTooltip('Sohbeti temizle'));
        await tester.pumpAndSettle();
        await tester.tap(find.text('Temizle'));
        await tester.pumpAndSettle();
        expect(find.text('Eski soru'), findsNothing);
        expect(find.text('Eski taslak'), findsNothing);
        expect(find.text('Merhaba! 👋'), findsOneWidget);
        await tester.enterText(_composer, 'Yeni soru');
        await tester.pump();
        await tester.tap(_send);
        await tester.pump();
        expect(requests.last, {'message': 'Yeni soru', 'history': []});
        old.complete(_reply('Gecikmiş eski yanıt'));
        await tester.pumpAndSettle();
        expect(find.text('Gecikmiş eski yanıt'), findsNothing);
        expect(find.text('NutriAI yanıt hazırlıyor...'), findsOneWidget);
        next.complete(_reply('Yeni yanıt'));
        await tester.pumpAndSettle();
        expect(find.text('Yeni yanıt'), findsOneWidget);
      },
      () => MockClient((request) {
        requests.add(
          jsonDecode(utf8.decode(request.bodyBytes)) as Map<String, dynamic>,
        );
        return requests.length == 1 ? old.future : next.future;
      }),
    );
  });

  testWidgets('temizleme hata bildirimi ve hatalı isteğin taslağını siler', (
    tester,
  ) async {
    await http.runWithClient(
      () async {
        await _open(tester);
        await tester.enterText(_composer, 'Hatalı soru');
        await tester.pump();
        await tester.tap(_send);
        await tester.pumpAndSettle();
        expect(find.textContaining('Mesaj gönderilemedi.'), findsOneWidget);
        await tester.tap(find.byTooltip('Sohbeti temizle'));
        await tester.pumpAndSettle();
        await tester.tap(find.text('Temizle'));
        await tester.pumpAndSettle();
        expect(find.textContaining('Mesaj gönderilemedi.'), findsNothing);
        expect(find.text('Hatalı soru'), findsNothing);
        expect(find.text('Merhaba! 👋'), findsOneWidget);
      },
      () =>
          MockClient((_) async => throw http.ClientException('offline')),
    );
  });

  test('sohbet gövdesi Unicode karakter ve UTF-8 bayt sınırlarını korur', () {
    final body = encodeChatRequest('Peki lif?', [
      for (var index = 0; index < 12; index++)
        {
          'role': index.isEven ? 'user' : 'assistant',
          'content': '$index${'🙂' * 2000}',
        },
    ]);
    final decoded = jsonDecode(body) as Map<String, dynamic>;
    final history = decoded['history'] as List<dynamic>;
    expect(utf8.encode(body).length, lessThanOrEqualTo(chatBodyMaxBytes));
    expect(decoded['message'], 'Peki lif?');
    expect(history.length, lessThan(chatHistoryMax));
    expect(history.first['role'], 'user');
    final last = history.last['content'] as String;
    expect(last, startsWith('11🙂'));
    expect(last.runes.length, chatHistoryContentMax);
  });

  testWidgets('gönderim son beş turu sırayla taşır', (tester) async {
    final requests = <Map<String, dynamic>>[];
    await http.runWithClient(
      () async {
        await _open(tester);
        for (var index = 0; index < 7; index++) {
          await tester.enterText(_composer, 'Soru $index');
          await tester.pump();
          await tester.tap(_send);
          await tester.pumpAndSettle();
        }
        expect(requests.last['message'], 'Soru 6');
        expect(requests.last['history'], [
          for (var index = 1; index <= 5; index++) ...[
            {'role': 'user', 'content': 'Soru $index'},
            {'role': 'assistant', 'content': 'Yanıt $index'},
          ],
        ]);
      },
      () => MockClient((request) async {
        requests.add(
          jsonDecode(utf8.decode(request.bodyBytes)) as Map<String, dynamic>,
        );
        return _reply('Yanıt ${requests.length - 1}');
      }),
    );
  });

  testWidgets('bozuk sunucu yanıtı yeni taslağın üzerine yazmaz', (
    tester,
  ) async {
    final pending = Completer<http.Response>();
    await http.runWithClient(() async {
      await _open(tester);
      await tester.enterText(_composer, 'İlk soru');
      await tester.pump();
      await tester.tap(_send);
      await tester.pump();
      await tester.enterText(_composer, 'Yeni taslak');
      pending.complete(http.Response('{', 200));
      await tester.pumpAndSettle();
      expect(find.text('Yeni taslak'), findsOneWidget);
      expect(find.text('İlk soru'), findsNothing);
      expect(
        find.textContaining('geçerli bir yanıt alınamadı'),
        findsOneWidget,
      );
    }, () => MockClient((_) => pending.future));
  });

  testWidgets(
    'güvenli yanıt normal mesajdır ve takip isteğine geçmiş eklenir',
    (tester) async {
      const first = 'Yumurta alerjim var.';
      const safeReply =
          'Sağlık durumunuz veya alerjiniz için uzmanınıza danışın.';
      final requests = <Object?>[];
      await http.runWithClient(
        () async {
          await _open(tester);
          await tester.enterText(_composer, first);
          await tester.pump();
          await tester.tap(_send);
          await tester.pumpAndSettle();
          expect(find.text(safeReply), findsOneWidget);
          await tester.enterText(_composer, 'Peki yumurta yiyebilir miyim?');
          await tester.pump();
          await tester.tap(_send);
          await tester.pumpAndSettle();
          expect(requests.last, {
            'message': 'Peki yumurta yiyebilir miyim?',
            'history': [
              {'role': 'user', 'content': first},
              {'role': 'assistant', 'content': safeReply},
            ],
          });
        },
        () => MockClient((request) async {
          requests.add(jsonDecode(utf8.decode(request.bodyBytes)));
          return _reply(safeReply);
        }),
      );
    },
  );

  testWidgets(
    'örnek soru yalnızca taslağı doldurur; açık gönderim tek istek açar',
    (tester) async {
      final requests = <Object>[];
      final pending = Completer<http.Response>();
      await http.runWithClient(
        () async {
          await _open(tester);
          expect(find.text('NutriAI Asistan'), findsOneWidget);
          expect(find.text('Yerel yapay zekâ · Ollama'), findsOneWidget);
          expect(
            find.textContaining('tıbbi tavsiye yerine geçmez'),
            findsOneWidget,
          );
          expect(tester.widget<IconButton>(_send).onPressed, isNull);
          await tester.tap(find.text(_example));
          await tester.pump();
          final field = find.byType(TextField);
          expect(tester.widget<TextField>(field).controller!.text, _example);
          expect(requests, isEmpty);
          await tester.tap(_send);
          await tester.tap(_send, warnIfMissed: false);
          await tester.pumpAndSettle();
          expect(requests, [
            {'message': _example, 'history': []},
          ]);
          expect(find.text('NutriAI yanıt hazırlıyor...'), findsOneWidget);
          expect(find.text('Lif nedir?'), findsNothing);
          expect(tester.widget<IconButton>(_send).onPressed, isNull);
          pending.complete(_reply('Etikette porsiyon miktarına bak.'));
          await tester.pumpAndSettle();
          expect(find.text('NutriAI yanıt hazırlıyor...'), findsNothing);
          expect(find.text('Etikette porsiyon miktarına bak.'), findsOneWidget);
          expect(
            find.ancestor(
              of: find.text('Etikette porsiyon miktarına bak.'),
              matching: find.byWidgetPredicate(
                (widget) =>
                    widget is Semantics && widget.properties.liveRegion == true,
              ),
            ),
            findsOneWidget,
          );
          await tester.tap(find.byTooltip('Tıbbi tavsiye uyarısı'));
          await tester.pumpAndSettle();
          expect(
            find.textContaining('tıbbi tavsiye yerine geçmez'),
            findsOneWidget,
          );
          await tester.tap(find.text('Kapat'));
          await tester.pumpAndSettle();
          expect(requests, hasLength(1));
          expect(
            tester.getCenter(find.text(_example)).dx,
            greaterThan(
              tester
                  .getCenter(find.text('Etikette porsiyon miktarına bak.'))
                  .dx,
            ),
          );
          await _tab(tester, 'Ana Sayfa');
          await _tab(tester, 'Sohbet');
          expect(find.text('Etikette porsiyon miktarına bak.'), findsOneWidget);
        },
        () => MockClient((request) {
          expect(request.url.path, '/api/chat/send');
          requests.add(jsonDecode(utf8.decode(request.bodyBytes)));
          return pending.future;
        }),
      );
    },
  );

  testWidgets(
    'bağlantı hatası taslağı korur ve klavyeden yeniden gönderilebilir',
    (tester) async {
      final requests = <Object>[];
      await http.runWithClient(
        () async {
          await _open(tester);
          final field = find.byType(TextField);
          await tester.enterText(field, 'Lif nedir?');
          await tester.testTextInput.receiveAction(TextInputAction.send);
          await tester.pumpAndSettle();
          expect(find.textContaining('Mesaj gönderilemedi.'), findsOneWidget);
          expect(
            tester.widget<TextField>(field).controller!.text,
            'Lif nedir?',
          );
          await tester.tap(_send);
          await tester.pumpAndSettle();
          expect(find.textContaining('Mesaj gönderilemedi.'), findsNothing);
          expect(find.text('Lif bir besin bileşenidir.'), findsOneWidget);
          expect(requests, [
            {'message': 'Lif nedir?', 'history': []},
            {'message': 'Lif nedir?', 'history': []},
          ]);
        },
        () => MockClient((request) async {
          requests.add(jsonDecode(utf8.decode(request.bodyBytes)));
          return requests.length == 1
              ? http.Response('', 503)
              : _reply('Lif bir besin bileşenidir.');
        }),
      );
    },
  );

  testWidgets('Ollama bağlantı hatası taslağı korur ve geçmişe eklenmeden yeniden denenir', (tester) async {
    final requests = <Object>[];
    await http.runWithClient(() async {
      await _open(tester);
      final field = find.byType(TextField);
      await tester.enterText(field, 'Protein nedir?');
      await tester.pump();
      await tester.tap(_send);
      await tester.pumpAndSettle();
      expect(find.textContaining('Mesaj gönderilemedi.'), findsOneWidget);
      expect(tester.widget<TextField>(field).controller!.text, 'Protein nedir?');
      await tester.tap(_send);
      await tester.pumpAndSettle();
      expect(find.text('Protein bir besin öğesidir.'), findsOneWidget);
      expect(requests, [
        {'message': 'Protein nedir?', 'history': []},
        {'message': 'Protein nedir?', 'history': []},
      ]);
    }, () => MockClient((request) async {
      requests.add(jsonDecode(utf8.decode(request.bodyBytes)));
      return requests.length == 1
          ? _reply("Yapay zekâ servisine bağlanılamadı. Lütfen Ollama'nın çalıştığını kontrol et.")
          : _reply('Protein bir besin öğesidir.');
    }));
  });

  for (final (width, scale) in [(320.0, 2.0), (390.0, 2.0), (430.0, 2.0), (1120.0, 1.0)]) {
    testWidgets('sohbet yerleşimi $width piksel ve $scale metin ölçeği', (
      tester,
    ) async {
      tester.view.devicePixelRatio = 1;
      tester.view.physicalSize = Size(width, 760);
      tester.platformDispatcher.textScaleFactorTestValue = scale;
      addTearDown(tester.view.resetDevicePixelRatio);
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
      addTearDown(tester.view.resetViewInsets);
      final reply = List.generate(
        12,
        (i) => '${i + 1}. Çiğ sebze, öğün ve ölçü bilgisi.',
      ).join('\n');
      await http.runWithClient(() async {
        await _open(tester);
        expect(find.byType(AssistantChatScreen), findsOneWidget);
        expect(tester.getSize(_composer).width, lessThanOrEqualTo(768));
        expect(tester.getCenter(_composer).dx, closeTo(width / 2, 1));
        expect(tester.getSize(_send).shortestSide, greaterThanOrEqualTo(48));
        final field = find.byType(TextField);
        await tester.enterText(
          field,
          'Porsiyon etiketini nasıl okuyabilirim?\nİkinci satır',
        );
        tester.view.viewInsets = const FakeViewPadding(bottom: 300);
        await tester.pumpAndSettle();
        final input = tester.widget<TextField>(field);
        expect(input.maxLines, greaterThan(1));
        expect(tester.getBottomRight(_send).dy, lessThanOrEqualTo(460));
        await tester.tap(_send);
        await tester.pumpAndSettle();
        expect(find.text(reply), findsOneWidget);
        expect(tester.takeException(), isNull);
      }, () => MockClient((request) async => _reply(reply)));
    });
  }
}
