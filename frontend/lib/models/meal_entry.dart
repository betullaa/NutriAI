import 'nutrition_models.dart';

enum MealCategory { breakfast, lunch, dinner, snack }

/// An immutable snapshot of one confirmed portion.
final class MealEntry {
  static const int currentSchemaVersion = 1;
  static final _entryIdPattern = RegExp(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$');
  static final _catalogIdPattern = RegExp(r'^[a-z0-9]+(?:_[a-z0-9]+)*$');
  static final _dayPattern = RegExp(r'^(\d{4})-(\d{2})-(\d{2})$');
  static final _timestampPattern = RegExp(
    r'^(\d{4}-\d{2}-\d{2})T([01]\d|2[0-3]):([0-5]\d):([0-5]\d)'
    r'(?:\.\d{1,6})?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)$',
  );

  factory MealEntry.fromCalculation({
    required NutritionCalculationResult result,
    required String entryId,
    required DateTime recordedAtUtc,
    required String consumedOnLocal,
    MealCategory? mealCategory,
  }) => MealEntry._(
    entryId: entryId,
    foodId: result.foodId,
    profileId: result.profileId,
    foodNameTr: result.foodNameTr,
    foodNameEn: result.foodNameEn,
    profileNameTr: result.profileNameTr,
    profileNameEn: result.profileNameEn,
    portionG: result.portionG,
    nutrients: result.nutrients,
    catalogVersion: result.catalogVersion,
    source: result.source,
    preparation: result.preparation,
    limitations: result.limitations,
    edibleBasis: result.edibleBasis,
    sourceVerification: result.sourceVerification,
    matchScope: result.matchScope,
    requiresUserConfirmation: result.requiresUserConfirmation,
    estimateNote: result.estimateNote,
    recordedAtUtc: recordedAtUtc,
    consumedOnLocal: consumedOnLocal,
    mealCategory: mealCategory,
  );

  factory MealEntry.fromJson(Object? value) {
    if (value is! Map<String, Object?>) {
      throw const FormatException('Öğün kaydı bir JSON nesnesi olmalı.');
    }

    T requiredField<T>(String key) {
      final field = value[key];
      if (field is! T) _invalid(key);
      return field;
    }

    if (requiredField<int>('schema_version') != currentSchemaVersion) {
      throw const FormatException('Desteklenmeyen öğün şema sürümü.');
    }

    final category = value['meal_category'];
    if (category != null &&
        (category is! String ||
            !MealCategory.values.any((item) => item.name == category))) {
      _invalid('meal_category');
    }

    return MealEntry._(
      entryId: requiredField<String>('entry_id'),
      foodId: requiredField<String>('food_id'),
      profileId: requiredField<String>('profile_id'),
      foodNameTr: requiredField<String>('food_name_tr'),
      foodNameEn: requiredField<String>('food_name_en'),
      profileNameTr: requiredField<String>('profile_name_tr'),
      profileNameEn: requiredField<String>('profile_name_en'),
      portionG: requiredField<num>('portion_g').toDouble(),
      nutrients: NutritionValues.fromJson(value['nutrients']),
      catalogVersion: requiredField<String>('catalog_version'),
      source: NutritionSource.fromJson(value['source']),
      preparation: requiredField<String>('preparation'),
      limitations: requiredField<String>('limitations'),
      edibleBasis: requiredField<String>('edible_basis'),
      sourceVerification: requiredField<String>('source_verification'),
      matchScope: requiredField<String>('match_scope'),
      requiresUserConfirmation: requiredField<bool>(
        'requires_user_confirmation',
      ),
      estimateNote: requiredField<String>('estimate_note'),
      recordedAtUtc: _parseTimestamp(requiredField<String>('recorded_at_utc')),
      consumedOnLocal: requiredField<String>('consumed_on_local'),
      mealCategory: category == null
          ? null
          : MealCategory.values.byName(category as String),
    );
  }

  MealEntry._({
    required this.entryId,
    required this.foodId,
    required this.profileId,
    required this.foodNameTr,
    required this.foodNameEn,
    required this.profileNameTr,
    required this.profileNameEn,
    required this.portionG,
    required this.nutrients,
    required this.catalogVersion,
    required this.source,
    required this.preparation,
    required this.limitations,
    required this.edibleBasis,
    required this.sourceVerification,
    required this.matchScope,
    required this.requiresUserConfirmation,
    required this.estimateNote,
    required DateTime recordedAtUtc,
    required this.consumedOnLocal,
    required this.mealCategory,
  }) : recordedAtUtc = recordedAtUtc.toUtc() {
    if (!_matches(_entryIdPattern, entryId)) _invalid('entry_id');
    if (!_matches(_catalogIdPattern, foodId)) _invalid('food_id');
    if (!_matches(_catalogIdPattern, profileId)) _invalid('profile_id');
    if (!portionG.isFinite || portionG < 0.01 || portionG > 10000) {
      _invalid('portion_g');
    }
    for (final field in {
      'food_name_tr': foodNameTr,
      'food_name_en': foodNameEn,
      'profile_name_tr': profileNameTr,
      'profile_name_en': profileNameEn,
      'catalog_version': catalogVersion,
      'preparation': preparation,
      'limitations': limitations,
    }.entries) {
      if (field.value.trim().isEmpty) _invalid(field.key);
    }
    if (edibleBasis != 'ready_to_eat_edible_portion') _invalid('edible_basis');
    if (sourceVerification != 'verified') _invalid('source_verification');
    if (matchScope != 'general_reference' && matchScope != 'specific_variant') {
      _invalid('match_scope');
    }
    if (!requiresUserConfirmation) _invalid('requires_user_confirmation');
    if (!isValidConsumedOnLocal(consumedOnLocal)) _invalid('consumed_on_local');
    if (this.recordedAtUtc.year < 1 || this.recordedAtUtc.year > 9999) {
      _invalid('recorded_at_utc');
    }
  }

  final String entryId;
  int get schemaVersion => currentSchemaVersion;
  final String foodId;

  /// Identifies the catalog nutrition profile for the food.
  final String profileId;
  final String foodNameTr;
  final String foodNameEn;
  final String profileNameTr;
  final String profileNameEn;
  final double portionG;
  final NutritionValues nutrients;
  final String catalogVersion;
  final NutritionSource source;
  final String preparation;
  final String limitations;
  final String edibleBasis;
  final String sourceVerification;
  final String matchScope;
  final bool requiresUserConfirmation;
  final String estimateNote;
  final DateTime recordedAtUtc;
  final String consumedOnLocal;
  final MealCategory? mealCategory;

  Map<String, Object?> toJson() => {
    'entry_id': entryId,
    'schema_version': schemaVersion,
    'food_id': foodId,
    'profile_id': profileId,
    'food_name_tr': foodNameTr,
    'food_name_en': foodNameEn,
    'profile_name_tr': profileNameTr,
    'profile_name_en': profileNameEn,
    'portion_g': portionG,
    'nutrients': <String, Object?>{
      'energy_kcal': nutrients.energyKcal,
      'protein_g': nutrients.proteinG,
      'carbs_total_g': nutrients.carbsTotalG,
      'carbs_available_g': nutrients.carbsAvailableG,
      'fat_g': nutrients.fatG,
      'fiber_g': nutrients.fiberG,
    },
    'catalog_version': catalogVersion,
    'source': <String, Object?>{
      'source_id': source.sourceId,
      'source_record_id': source.sourceRecordId,
      'original_food_description': source.originalFoodDescription,
      'source_release': source.sourceRelease,
      'source_url': source.sourceUrl,
      'license': source.license,
      'attribution': source.attribution,
      'method': source.method,
      'fndds_food_code': source.fnddsFoodCode,
      'fdc_id': source.fdcId,
    },
    'preparation': preparation,
    'limitations': limitations,
    'edible_basis': edibleBasis,
    'source_verification': sourceVerification,
    'match_scope': matchScope,
    'requires_user_confirmation': requiresUserConfirmation,
    'estimate_note': estimateNote,
    'recorded_at_utc': recordedAtUtc.toIso8601String(),
    'consumed_on_local': consumedOnLocal,
    'meal_category': mealCategory?.name,
  };

  static Never _invalid(String field) =>
      throw FormatException('Geçersiz öğün alanı: $field.');

  static bool _matches(RegExp pattern, String value) =>
      pattern.matchAsPrefix(value)?.end == value.length;

  /// Validates the calendar date shared by entries and day queries.
  static bool isValidConsumedOnLocal(String value) {
    final match = _dayPattern.matchAsPrefix(value);
    if (match == null || match.end != value.length) return false;
    final year = int.parse(match[1]!);
    final month = int.parse(match[2]!);
    final day = int.parse(match[3]!);
    final date = DateTime.utc(year, month, day);
    return year > 0 &&
        date.year == year &&
        date.month == month &&
        date.day == day;
  }

  static DateTime _parseTimestamp(String value) {
    final match = _timestampPattern.matchAsPrefix(value);
    if (match == null ||
        match.end != value.length ||
        !isValidConsumedOnLocal(match[1]!)) {
      _invalid('recorded_at_utc');
    }
    return DateTime.parse(value).toUtc();
  }
}
