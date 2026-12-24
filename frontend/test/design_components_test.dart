import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:nutri_ai/app/theme.dart';
import 'package:nutri_ai/widgets/design_components.dart';

double _contrast(Color first, Color second) {
  final a = first.computeLuminance();
  final b = second.computeLuminance();
  return a > b ? (a + 0.05) / (b + 0.05) : (b + 0.05) / (a + 0.05);
}

Widget _app(Widget content, {double textScale = 1}) => MaterialApp(
  theme: NutriTheme.lightTheme,
  builder: (context, child) => MediaQuery(
    data: MediaQuery.of(
      context,
    ).copyWith(textScaler: TextScaler.linear(textScale)),
    child: child!,
  ),
  home: Scaffold(body: SingleChildScrollView(child: content)),
);

void main() {
  testWidgets(
    'theme exposes Material 3 brand, accessible text and status roles',
    (tester) async {
      final anchor = GlobalKey();
      await tester.pumpWidget(_app(SizedBox(key: anchor)));
      final theme = Theme.of(anchor.currentContext!);
      final colors = theme.colorScheme;
      expect(theme.useMaterial3, isTrue);
      expect(colors.primary, const Color(0xFF7C3AED));
      expect(colors.secondary, const Color(0xFFFACC15));
      expect(theme.scaffoldBackgroundColor, const Color(0xFFF9F7FF));
      expect(colors.onSecondary, NutriColors.textPrimary);
      expect(
        _contrast(colors.secondary, colors.onSecondary),
        greaterThanOrEqualTo(4.5),
      );
      expect(
        _contrast(colors.primary, colors.onPrimary),
        greaterThanOrEqualTo(4.5),
      );
      expect(
        _contrast(
          theme.inputDecorationTheme.errorStyle!.color!,
          theme.inputDecorationTheme.fillColor!,
        ),
        greaterThanOrEqualTo(4.5),
      );
      expect(
        _contrast(NutriColors.success, NutriColors.successSurface),
        greaterThanOrEqualTo(4.5),
      );
      expect(
        _contrast(NutriColors.warning, NutriColors.accentSurface),
        greaterThanOrEqualTo(4.5),
      );
      expect(
        theme.textTheme.titleMedium!.fontSize,
        greaterThan(theme.textTheme.bodySmall!.fontSize!),
      );
      expect(
        (theme.cardTheme.shape! as RoundedRectangleBorder).side.width,
        greaterThan(0),
      );
    },
  );

  testWidgets(
    'actions have touch targets and retain keyboard and disabled behavior',
    (tester) async {
      var activations = 0;
      final focus = FocusNode();
      final nextFocus = FocusNode();
      addTearDown(focus.dispose);
      addTearDown(nextFocus.dispose);
      await tester.pumpWidget(
        _app(
          Column(
            children: [
              FilledButton(
                focusNode: focus,
                onPressed: () => activations++,
                child: const Text('Kaydet'),
              ),
              const FilledButton(onPressed: null, child: Text('Devre dışı')),
              ElevatedButton(
                focusNode: nextFocus,
                onPressed: () {},
                child: const Text('Devam et'),
              ),
              OutlinedButton(onPressed: () {}, child: const Text('Düzenle')),
              TextButton(onPressed: () {}, child: const Text('Vazgeç')),
              IconButton(
                onPressed: () {},
                tooltip: 'Yenile',
                icon: const Icon(Icons.refresh),
              ),
            ],
          ),
        ),
      );
      for (final finder in [
        find.widgetWithText(FilledButton, 'Kaydet'),
        find.byType(ElevatedButton),
        find.byType(OutlinedButton),
        find.byType(TextButton),
        find.byType(IconButton),
      ]) {
        expect(tester.getSize(finder).height, greaterThanOrEqualTo(48));
      }
      expect(
        tester.getSize(find.byType(IconButton)).width,
        greaterThanOrEqualTo(48),
      );
      expect(find.byTooltip('Yenile'), findsOneWidget);
      await tester.tap(find.text('Devre dışı'));
      expect(activations, 0);
      focus.requestFocus();
      await tester.pump();
      expect(focus.hasFocus, isTrue);
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      expect(activations, 1);
      await tester.sendKeyEvent(LogicalKeyboardKey.tab);
      await tester.pumpAndSettle();
      expect(nextFocus.hasFocus, isTrue);
      final border = NutriTheme.lightTheme.outlinedButtonTheme.style!.side!;
      expect(
        border.resolve({WidgetState.focused})!.width,
        greaterThan(border.resolve({})!.width),
      );
    },
  );

  testWidgets(
    'long Turkish text, nutrient values and statuses wrap at 2x on a narrow screen',
    (tester) async {
      tester.view.devicePixelRatio = 1;
      tester.view.physicalSize = const Size(300, 600);
      addTearDown(tester.view.resetDevicePixelRatio);
      addTearDown(tester.view.resetPhysicalSize);
      const title = 'Öğle yemeğinin porsiyon ve besin değerleri';
      const description =
          'Tahmini değerler kayıtlı hazırlanış ve kaynak bilgilerine dayanır.';
      await tester.pumpWidget(
        _app(
          const Padding(
            padding: EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                NutriSectionHeading(title, description: description),
                NutriStatusMessage(
                  status: NutriStatus.loading,
                  message: 'Kayıtlı öğünler yükleniyor…',
                ),
                NutriStatusMessage(
                  status: NutriStatus.empty,
                  message: 'Seçilen tarihte öğün bulunamadı.',
                ),
                NutriStatusMessage(
                  status: NutriStatus.error,
                  message: 'Geçmiş okunamadı. Lütfen yeniden deneyin.',
                ),
                NutrientValueLine(
                  label: 'Enerji',
                  value: 660,
                  unit: 'kcal',
                  emphasized: true,
                ),
                NutrientValueLine(label: 'Protein', value: 0, unit: 'g'),
                NutrientValueLine(label: 'Lif', value: 0.001, unit: 'g'),
                NutrientValueLine(
                  label: 'Kullanılabilir karbonhidrat',
                  value: null,
                  unit: 'g',
                ),
                NutrientValueLine(
                  label: 'Toplam karbonhidrat',
                  value: 1.25,
                  unit: 'g',
                  isPartial: true,
                ),
              ],
            ),
          ),
          textScale: 2,
        ),
      );
      for (final label in [
        title,
        description,
        'Kayıtlı öğünler yükleniyor…',
        'Seçilen tarihte öğün bulunamadı.',
        'Geçmiş okunamadı. Lütfen yeniden deneyin.',
        'Enerji: 660 kcal',
        'Protein: 0 g',
        'Lif: 0,01 g’den az',
        'Kullanılabilir karbonhidrat: Veri yok',
        'Toplam karbonhidrat: 1,25 g · Kısmi toplam',
      ]) {
        expect(find.text(label), findsOneWidget);
      }
      expect(find.byIcon(Icons.hourglass_top_rounded), findsOneWidget);
      expect(find.byIcon(Icons.inbox_outlined), findsOneWidget);
      expect(find.byIcon(Icons.error_outline_rounded), findsOneWidget);
      expect(tester.takeException(), isNull);
    },
  );
}
