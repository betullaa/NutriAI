String nutritionScopeLabel(String scope) => scope == 'general_reference'
    ? 'Genel referans profili'
    : 'Belirli bir hazırlanış veya tarif türüne ait profil';

String formatNutrient(double? value, String unit) {
  if (value == null) return 'Veri yok';
  if (value >= 1e21) {
    return '${value.toStringAsExponential(2).replaceFirst('.', ',')} $unit';
  }
  // Display rounding does not mutate the stored nutrient values.
  final scaled = value * 100;
  final rounded = (scaled + scaled * 1e-15).roundToDouble() / 100;
  if (value > 0 && rounded == 0) return '0,01 $unit’den az';
  final number = rounded.toStringAsFixed(2).replaceFirst(RegExp(r'\.?0+$'), '');
  return '${number.replaceFirst('.', ',')} $unit';
}
