import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:nutri_ai/main.dart';

void main() {
  testWidgets('NutriApp Türkçe Material ve takvim yerel ayarlarını sağlar', (
    tester,
  ) async {
    await tester.pumpWidget(const NutriApp());
    await tester.pumpAndSettle();
    final context = tester.element(find.text('NutriAI'));
    expect(Localizations.localeOf(context), const Locale('tr', 'TR'));
    final strings = MaterialLocalizations.of(context);
    final date = DateTime(2026, 12, 24);
    expect(strings.formatMonthYear(date), 'Aralık 2026');
    expect(strings.formatFullDate(date), contains('Perşembe'));
    expect(strings.firstDayOfWeekIndex, 1);
    expect(strings.formatCompactDate(date), '24.12.2026');
    expect(strings.parseCompactDate('24.12.2026'), date);
    expect(strings.invalidDateFormatLabel, 'Geçersiz biçim.');
    expect(strings.inputDateModeButtonLabel, 'Girişe geç');
    expect(strings.backButtonTooltip, 'Geri');
  });

  testWidgets(
    'NutriApp açılışta ana sayfa başlığını, analiz butonunu ve dört sekmeyi gösterir',
    (WidgetTester tester) async {
      await tester.pumpWidget(const NutriApp());

      // Ana sayfa başlıkları
      expect(find.text('NutriAI'), findsOneWidget);
      expect(find.text('MERHABA! 👋'), findsOneWidget);
      expect(find.text('Bugünkü tüketim'), findsOneWidget);
      expect(
        find.text('Fotoğraf ekle veya yemeğini manuel seç.'),
        findsOneWidget,
      );

      // Ana sayfadaki yemek analizi çağrı butonu
      final heroAnalyzeButton = find.widgetWithText(
        FilledButton,
        'Yemek Analiz Et',
      );
      expect(heroAnalyzeButton, findsOneWidget);
      expect(
        tester.widget<FilledButton>(heroAnalyzeButton).onPressed,
        isNotNull,
      );
      expect(
        tester.getTopLeft(find.text('Bugünkü tüketim')).dy,
        lessThan(tester.getTopLeft(heroAnalyzeButton).dy),
      );

      // Alt gezinme çubuğundaki dört sekme
      expect(find.byType(NavigationDestination), findsNWidgets(4));
      expect(
        find.descendant(
          of: find.byType(NavigationBar),
          matching: find.text('Ana Sayfa'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byType(NavigationBar),
          matching: find.text('Analiz'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byType(NavigationBar),
          matching: find.text('Sohbet'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byType(NavigationBar),
          matching: find.text('Profil'),
        ),
        findsOneWidget,
      );
    },
  );
}
