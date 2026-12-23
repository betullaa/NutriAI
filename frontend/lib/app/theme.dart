// =============================================================================
// NutriAI — Material 3 Açık Tema Tanımı
// =============================================================================
//
// Bu dosya, NutriAI Flutter uygulamasının tüm görsel kimliğini tek bir
// noktadan yönetir. Tüm ekranlar ve widget'lar buradaki sabitleri kullanır.
//
// Renk paleti:
//   Primary (Ana Mor)    : #7C3AED
//   Primary Dark         : #5B21B6
//   Secondary (Sarı)     : #FACC15
//   Surface Variant      : #EDE9FE
//   Background           : #F9F7FF
//
// Kullanım:
//   import 'package:nutri_ai/app/theme.dart';
//   MaterialApp(theme: NutriTheme.lightTheme, ...)
// =============================================================================

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

// ── Renk Sabitleri ───────────────────────────────────────────────────────────

/// NutriAI renk paletini merkezi olarak tanımlar.
/// Tema dışında doğrudan renk kullanımı gerektiğinde bu sınıfa başvurulur.
class NutriColors {
  NutriColors._(); // Örnekleme engeli

  // Ana mor tonları
  static const Color primary = Color(0xFF7C3AED);
  static const Color primaryDark = Color(0xFF5B21B6);
  static const Color primaryLight = Color(0xFFA78BFA);
  static const Color primarySurface = Color(0xFFEDE9FE);
  static const Color accent = Color(0xFFFACC15);
  static const Color accentSurface = Color(0xFFFFF7D6);

  // Arka plan ve yüzeyler
  static const Color background = Color(0xFFF9F7FF);
  static const Color surface = Color(0xFFFFFFFF);
  static const Color surfaceVariant = Color(0xFFF3F0FF);

  // Metin renkleri
  static const Color textPrimary = Color(0xFF1E1B4B);
  static const Color textSecondary = Color(0xFF6B7280);
  static const Color textOnPrimary = Color(0xFFFFFFFF);

  // Durum renkleri
  static const Color success = Color(0xFF166534);
  static const Color successSurface = Color(0xFFDCFCE7);
  static const Color warning = Color(0xFF854D0E);
  static const Color error = Color(0xFFB91C1C);
  static const Color errorSurface = Color(0xFFFEE2E2);
  static const Color info = Color(0xFF1D4ED8);

  // Kenarlık ve ayırıcılar
  static const Color border = Color(0xFFE5DEF2);
  static const Color divider = Color(0xFFF0EBF8);
  static const Color controlOutline = Color(0xFF82778F);
}

// ── Aralık ve Boyut Sabitleri ────────────────────────────────────────────────

/// Uygulamadaki padding, margin ve boşluk değerlerini standartlaştırır.
class NutriSpacing {
  NutriSpacing._();

  static const double xs = 4.0;
  static const double sm = 8.0;
  static const double md = 16.0;
  static const double lg = 24.0;
  static const double xl = 32.0;
  static const double xxl = 48.0;
}

/// Köşe yuvarlatma yarıçaplarını standartlaştırır.
class NutriRadius {
  NutriRadius._();

  static const double sm = 8.0;
  static const double md = 12.0;
  static const double lg = 16.0;
  static const double xl = 24.0;
  static const double full = 28.0; // Butonlar için tam yuvarlak

  static BorderRadius get smAll => BorderRadius.circular(sm);
  static BorderRadius get mdAll => BorderRadius.circular(md);
  static BorderRadius get lgAll => BorderRadius.circular(lg);
  static BorderRadius get xlAll => BorderRadius.circular(xl);
  static BorderRadius get fullAll => BorderRadius.circular(full);
}

// ── Tema Sınıfı ──────────────────────────────────────────────────────────────

/// NutriAI Material 3 tema yapılandırmasını sağlar.
class NutriTheme {
  NutriTheme._();

  // ── Color Scheme ─────────────────────────────────────────────────────────

  static const ColorScheme _colorScheme = ColorScheme(
    brightness: Brightness.light,

    // Ana renkler
    primary: NutriColors.primary,
    onPrimary: NutriColors.textOnPrimary,
    primaryContainer: NutriColors.primarySurface,
    onPrimaryContainer: NutriColors.primaryDark,

    // İkincil renkler
    secondary: NutriColors.accent,
    onSecondary: NutriColors.textPrimary,
    secondaryContainer: NutriColors.accentSurface,
    onSecondaryContainer: NutriColors.textPrimary,

    // Üçüncül — bilgi vurguları için
    tertiary: NutriColors.info,
    onTertiary: NutriColors.textOnPrimary,
    tertiaryContainer: Color(0xFFDBEAFE),
    onTertiaryContainer: Color(0xFF1E3A5F),

    // Hata
    error: NutriColors.error,
    onError: NutriColors.textOnPrimary,
    errorContainer: NutriColors.errorSurface,
    onErrorContainer: Color(0xFF991B1B),

    // Yüzey ve arka plan
    surface: NutriColors.surface,
    onSurface: NutriColors.textPrimary,
    surfaceContainerLow: NutriColors.background,
    surfaceContainerHighest: NutriColors.primarySurface,
    onSurfaceVariant: NutriColors.textSecondary,

    // Kenarlık ve gölgeler
    outline: NutriColors.controlOutline,
    outlineVariant: NutriColors.border,
    shadow: Colors.black,
    scrim: Colors.black,

    inverseSurface: NutriColors.textPrimary,
    onInverseSurface: NutriColors.surface,
    inversePrimary: NutriColors.primaryLight,
  );

  // ── Tipografi ────────────────────────────────────────────────────────────
  //
  // Harici font paketi kurmadan, Türkçe karakterleri (ş, ç, ğ, ı, ö, ü)
  // sorunsuz destekleyen varsayılan Material tipografisi kullanılır.
  // letterSpacing ve height değerleri Türkçe metinlerde okunabilirlik için
  // optimize edilmiştir.

  static TextTheme get _textTheme => const TextTheme(
    // Büyük başlıklar — karşılama ve ana ekran
    displayLarge: TextStyle(
      fontSize: 32,
      fontWeight: FontWeight.w700,
      letterSpacing: -0.5,
      height: 1.2,
      color: NutriColors.textPrimary,
    ),
    displayMedium: TextStyle(
      fontSize: 28,
      fontWeight: FontWeight.w700,
      letterSpacing: -0.25,
      height: 1.25,
      color: NutriColors.textPrimary,
    ),
    displaySmall: TextStyle(
      fontSize: 24,
      fontWeight: FontWeight.w600,
      height: 1.3,
      color: NutriColors.textPrimary,
    ),

    // Sayfa ve bölüm başlıkları
    headlineLarge: TextStyle(
      fontSize: 22,
      fontWeight: FontWeight.w600,
      height: 1.3,
      color: NutriColors.textPrimary,
    ),
    headlineMedium: TextStyle(
      fontSize: 20,
      fontWeight: FontWeight.w600,
      height: 1.35,
      color: NutriColors.textPrimary,
    ),
    headlineSmall: TextStyle(
      fontSize: 18,
      fontWeight: FontWeight.w600,
      height: 1.35,
      color: NutriColors.textPrimary,
    ),

    // Kart ve bölüm alt başlıkları
    titleLarge: TextStyle(
      fontSize: 18,
      fontWeight: FontWeight.w500,
      height: 1.4,
      color: NutriColors.textPrimary,
    ),
    titleMedium: TextStyle(
      fontSize: 16,
      fontWeight: FontWeight.w500,
      letterSpacing: 0.15,
      height: 1.4,
      color: NutriColors.textPrimary,
    ),
    titleSmall: TextStyle(
      fontSize: 14,
      fontWeight: FontWeight.w500,
      letterSpacing: 0.1,
      height: 1.4,
      color: NutriColors.textPrimary,
    ),

    // Gövde metni — ana içerik
    bodyLarge: TextStyle(
      fontSize: 16,
      fontWeight: FontWeight.w400,
      letterSpacing: 0.15,
      height: 1.5,
      color: NutriColors.textPrimary,
    ),
    bodyMedium: TextStyle(
      fontSize: 14,
      fontWeight: FontWeight.w400,
      letterSpacing: 0.25,
      height: 1.5,
      color: NutriColors.textPrimary,
    ),
    bodySmall: TextStyle(
      fontSize: 13,
      fontWeight: FontWeight.w400,
      letterSpacing: 0.4,
      height: 1.5,
      color: NutriColors.textSecondary,
    ),

    // Etiketler — butonlar, chip'ler, küçük bilgi metinleri
    labelLarge: TextStyle(
      fontSize: 16,
      fontWeight: FontWeight.w500,
      letterSpacing: 0.1,
      height: 1.4,
      color: NutriColors.textPrimary,
    ),
    labelMedium: TextStyle(
      fontSize: 14,
      fontWeight: FontWeight.w500,
      letterSpacing: 0.5,
      height: 1.4,
      color: NutriColors.textSecondary,
    ),
    labelSmall: TextStyle(
      fontSize: 12,
      fontWeight: FontWeight.w500,
      letterSpacing: 0.5,
      height: 1.4,
      color: NutriColors.textSecondary,
    ),
  );

  // ── Bileşen Temaları ─────────────────────────────────────────────────────

  static ButtonStyle get _actionStyle => ButtonStyle(
    minimumSize: const WidgetStatePropertyAll(Size(48, 48)),
    padding: const WidgetStatePropertyAll(
      EdgeInsets.symmetric(
        horizontal: NutriSpacing.md,
        vertical: NutriSpacing.sm,
      ),
    ),
    tapTargetSize: MaterialTapTargetSize.padded,
    visualDensity: VisualDensity.standard,
    shape: WidgetStatePropertyAll(
      RoundedRectangleBorder(borderRadius: NutriRadius.mdAll),
    ),
    textStyle: WidgetStatePropertyAll(_textTheme.labelLarge),
  );

  static FilledButtonThemeData get _filledButtonTheme =>
      FilledButtonThemeData(style: _actionStyle);

  static IconButtonThemeData get _iconButtonTheme => IconButtonThemeData(
    style: IconButton.styleFrom(
      minimumSize: const Size.square(48),
      visualDensity: VisualDensity.standard,
      tapTargetSize: MaterialTapTargetSize.padded,
    ),
  );

  /// AppBar — mor arka plan, beyaz metin, yükseltme yok
  static AppBarTheme get _appBarTheme => const AppBarTheme(
    backgroundColor: NutriColors.primary,
    foregroundColor: NutriColors.textOnPrimary,
    elevation: 0,
    centerTitle: true,
    scrolledUnderElevation: 2,
    systemOverlayStyle: SystemUiOverlayStyle(
      statusBarColor: Colors.transparent,
      statusBarIconBrightness: Brightness.light,
      statusBarBrightness: Brightness.dark,
    ),
    titleTextStyle: TextStyle(
      fontSize: 18,
      fontWeight: FontWeight.w600,
      letterSpacing: 0.15,
      color: NutriColors.textOnPrimary,
    ),
    iconTheme: IconThemeData(color: NutriColors.textOnPrimary, size: 24),
  );

  /// ElevatedButton — ana eylem butonları (CTA)
  static ElevatedButtonThemeData get _elevatedButtonTheme =>
      ElevatedButtonThemeData(
        style: _actionStyle.merge(
          ElevatedButton.styleFrom(
            backgroundColor: NutriColors.primary,
            foregroundColor: NutriColors.textOnPrimary,
            disabledBackgroundColor: NutriColors.divider,
            disabledForegroundColor: NutriColors.textSecondary,
            elevation: 2,
            shadowColor: NutriColors.primary.withValues(alpha: 0.3),
          ),
        ),
      );

  /// OutlinedButton — ikincil eylem butonları
  static OutlinedButtonThemeData get _outlinedButtonTheme =>
      OutlinedButtonThemeData(
        style: _actionStyle.copyWith(
          side: WidgetStateProperty.resolveWith(
            (states) => switch (states) {
              _ when states.contains(WidgetState.disabled) => const BorderSide(
                color: NutriColors.border,
              ),
              _ when states.contains(WidgetState.focused) => const BorderSide(
                color: NutriColors.primary,
                width: 2,
              ),
              _ => const BorderSide(color: NutriColors.controlOutline),
            },
          ),
        ),
      );

  /// TextButton — üçüncül eylemler ve bağlantılar
  static TextButtonThemeData get _textButtonTheme => TextButtonThemeData(
    style: _actionStyle.copyWith(
      textStyle: WidgetStatePropertyAll(_textTheme.labelMedium),
    ),
  );

  /// FloatingActionButton — kamera/analiz hızlı erişimi
  static FloatingActionButtonThemeData get _fabTheme =>
      const FloatingActionButtonThemeData(
        backgroundColor: NutriColors.primary,
        foregroundColor: NutriColors.textOnPrimary,
        elevation: 4,
        focusElevation: 6,
        hoverElevation: 8,
        shape: CircleBorder(),
        sizeConstraints: BoxConstraints.tightFor(width: 60, height: 60),
      );

  /// Card — sonuç kartları, tahmin kartları
  static CardThemeData get _cardTheme => CardThemeData(
    color: NutriColors.surface,
    elevation: 0,
    shadowColor: NutriColors.primary.withValues(alpha: 0.08),
    surfaceTintColor: Colors.transparent,
    shape: RoundedRectangleBorder(
      borderRadius: NutriRadius.lgAll,
      side: const BorderSide(color: NutriColors.border),
    ),
    margin: const EdgeInsets.symmetric(vertical: NutriSpacing.xs),
  );

  /// InputDecoration — arama, sohbet girişi ve form alanları
  static InputDecorationTheme get _inputDecorationTheme => InputDecorationTheme(
    filled: true,
    fillColor: NutriColors.surfaceVariant,
    contentPadding: const EdgeInsets.symmetric(
      horizontal: NutriSpacing.md,
      vertical: NutriSpacing.md,
    ),

    // Kenarlık stilleri
    border: OutlineInputBorder(
      borderRadius: NutriRadius.mdAll,
      borderSide: const BorderSide(color: NutriColors.controlOutline),
    ),
    enabledBorder: OutlineInputBorder(
      borderRadius: NutriRadius.mdAll,
      borderSide: const BorderSide(color: NutriColors.controlOutline),
    ),
    focusedBorder: OutlineInputBorder(
      borderRadius: NutriRadius.mdAll,
      borderSide: const BorderSide(color: NutriColors.primary, width: 2),
    ),
    errorBorder: OutlineInputBorder(
      borderRadius: NutriRadius.mdAll,
      borderSide: const BorderSide(color: NutriColors.error),
    ),
    focusedErrorBorder: OutlineInputBorder(
      borderRadius: NutriRadius.mdAll,
      borderSide: const BorderSide(color: NutriColors.error, width: 2),
    ),

    // Metin stilleri
    hintStyle: const TextStyle(
      color: NutriColors.textSecondary,
      fontSize: 14,
      fontWeight: FontWeight.w400,
    ),
    labelStyle: const TextStyle(
      color: NutriColors.textSecondary,
      fontSize: 14,
      fontWeight: FontWeight.w500,
    ),
    floatingLabelStyle: const TextStyle(
      color: NutriColors.primary,
      fontSize: 14,
      fontWeight: FontWeight.w500,
    ),
    errorStyle: const TextStyle(color: NutriColors.error, fontSize: 12),
    errorMaxLines: 4,
    prefixIconColor: NutriColors.textSecondary,
    suffixIconColor: NutriColors.textSecondary,
  );

  static DropdownMenuThemeData get _dropdownMenuTheme => DropdownMenuThemeData(
    textStyle: _textTheme.bodyMedium,
    inputDecorationTheme: _inputDecorationTheme,
    menuStyle: MenuStyle(
      backgroundColor: const WidgetStatePropertyAll(NutriColors.surface),
      shape: WidgetStatePropertyAll(
        RoundedRectangleBorder(
          borderRadius: NutriRadius.mdAll,
          side: const BorderSide(color: NutriColors.border),
        ),
      ),
    ),
  );

  /// BottomNavigationBar — ana sayfa alt navigasyonu
  static NavigationBarThemeData get _navigationBarTheme =>
      NavigationBarThemeData(
        backgroundColor: NutriColors.surface,
        indicatorColor: NutriColors.primarySurface,
        elevation: 3,
        shadowColor: Colors.black26,
        height: 72,
        labelBehavior: NavigationDestinationLabelBehavior.alwaysShow,
        iconTheme: WidgetStateProperty.resolveWith((states) {
          if (states.contains(WidgetState.selected)) {
            return const IconThemeData(color: NutriColors.primary, size: 24);
          }
          return const IconThemeData(
            color: NutriColors.textSecondary,
            size: 24,
          );
        }),
        labelTextStyle: WidgetStateProperty.resolveWith((states) {
          if (states.contains(WidgetState.selected)) {
            return const TextStyle(
              fontSize: 12,
              fontWeight: FontWeight.w600,
              color: NutriColors.primary,
            );
          }
          return const TextStyle(
            fontSize: 12,
            fontWeight: FontWeight.w400,
            color: NutriColors.textSecondary,
          );
        }),
      );

  /// Chip — etiketler ve filtreler (güven seviyesi göstergesi vb.)
  static ChipThemeData get _chipTheme => ChipThemeData(
    backgroundColor: NutriColors.surface,
    selectedColor: NutriColors.primarySurface,
    disabledColor: NutriColors.divider,
    labelStyle: const TextStyle(
      fontSize: 13,
      fontWeight: FontWeight.w500,
      color: NutriColors.primaryDark,
    ),
    secondaryLabelStyle: const TextStyle(
      fontSize: 13,
      fontWeight: FontWeight.w500,
      color: NutriColors.primaryDark,
    ),
    shape: RoundedRectangleBorder(borderRadius: NutriRadius.fullAll),
    side: const BorderSide(color: NutriColors.border),
    checkmarkColor: NutriColors.primaryDark,
    padding: const EdgeInsets.symmetric(
      horizontal: NutriSpacing.sm,
      vertical: NutriSpacing.xs,
    ),
  );

  /// Dialog — onay ve bilgi diyalogları
  static DialogThemeData get _dialogTheme => DialogThemeData(
    backgroundColor: NutriColors.surface,
    surfaceTintColor: Colors.transparent,
    elevation: 6,
    shape: RoundedRectangleBorder(borderRadius: NutriRadius.xlAll),
    actionsPadding: const EdgeInsets.fromLTRB(
      NutriSpacing.md,
      0,
      NutriSpacing.md,
      NutriSpacing.sm,
    ),
    titleTextStyle: const TextStyle(
      fontSize: 20,
      fontWeight: FontWeight.w600,
      color: NutriColors.textPrimary,
    ),
    contentTextStyle: const TextStyle(
      fontSize: 14,
      fontWeight: FontWeight.w400,
      height: 1.5,
      color: NutriColors.textSecondary,
    ),
  );

  /// SnackBar — kısa bildirimler ve hata mesajları
  static SnackBarThemeData get _snackBarTheme => SnackBarThemeData(
    backgroundColor: NutriColors.textPrimary,
    contentTextStyle: const TextStyle(
      fontSize: 14,
      fontWeight: FontWeight.w400,
      color: NutriColors.surface,
    ),
    shape: RoundedRectangleBorder(borderRadius: NutriRadius.mdAll),
    behavior: SnackBarBehavior.floating,
    elevation: 4,
    insetPadding: const EdgeInsets.symmetric(
      horizontal: NutriSpacing.md,
      vertical: NutriSpacing.sm,
    ),
    actionTextColor: NutriColors.primaryLight,
  );

  /// Divider — bölüm ayırıcıları
  static const DividerThemeData _dividerTheme = DividerThemeData(
    color: NutriColors.divider,
    thickness: 1,
    space: 1,
  );

  /// ProgressIndicator — yükleme göstergeleri
  static const ProgressIndicatorThemeData _progressTheme =
      ProgressIndicatorThemeData(
        color: NutriColors.primary,
        linearTrackColor: NutriColors.primarySurface,
        circularTrackColor: NutriColors.primarySurface,
      );

  // ── Ana Tema Birleştirme ─────────────────────────────────────────────────

  /// NutriAI açık tema. `MaterialApp(theme: NutriTheme.lightTheme)` ile kullanılır.
  static ThemeData get lightTheme => ThemeData(
    useMaterial3: true,
    brightness: Brightness.light,
    colorScheme: _colorScheme,
    scaffoldBackgroundColor: NutriColors.background,

    // Tipografi
    textTheme: _textTheme,

    // Bileşen temaları
    appBarTheme: _appBarTheme,
    filledButtonTheme: _filledButtonTheme,
    elevatedButtonTheme: _elevatedButtonTheme,
    outlinedButtonTheme: _outlinedButtonTheme,
    textButtonTheme: _textButtonTheme,
    floatingActionButtonTheme: _fabTheme,
    cardTheme: _cardTheme,
    inputDecorationTheme: _inputDecorationTheme,
    dropdownMenuTheme: _dropdownMenuTheme,
    iconButtonTheme: _iconButtonTheme,
    navigationBarTheme: _navigationBarTheme,
    chipTheme: _chipTheme,
    dialogTheme: _dialogTheme,
    snackBarTheme: _snackBarTheme,
    dividerTheme: _dividerTheme,
    progressIndicatorTheme: _progressTheme,

    // Splash ve ripple efektleri
    splashColor: NutriColors.primary.withValues(alpha: 0.08),
    highlightColor: NutriColors.primary.withValues(alpha: 0.04),
    splashFactory: InkSparkle.splashFactory,

    // Sayfa geçiş animasyonu
    pageTransitionsTheme: const PageTransitionsTheme(
      builders: {
        TargetPlatform.android: FadeUpwardsPageTransitionsBuilder(),
        TargetPlatform.iOS: FadeUpwardsPageTransitionsBuilder(),
        TargetPlatform.windows: FadeUpwardsPageTransitionsBuilder(),
      },
    ),

    // Genel görsel ayarlar
    visualDensity: VisualDensity.adaptivePlatformDensity,
  );
}
