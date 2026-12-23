import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:nutri_ai/main.dart';

void main() {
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
