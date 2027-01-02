import 'nutrition_models.dart';

enum MealCategory { breakfast, lunch, dinner, snack }

enum MealSourceType { verifiedCatalog, userEntered }

enum ManualAmountUnit { gram, milliliter, portion }

abstract interface class MealRecord {
  String get entryId;
  DateTime get recordedAtUtc;
  String get consumedOnLocal;
  MealSourceType get sourceType;
  NutrientValues get nutrients;
  Map<String, Object?> toJson();
}

/// A user-confirmed snapshot of nutrition values entered from a label.
final class ManualMealEntry implements MealRecord {
  ManualMealEntry({
    required this.entryId,
    required this.productName,
    required this.amount,
    required this.amountUnit,
    required this.nutrients,
    required this.recordedAtUtc,
    required this.consumedOnLocal,
    required this.confirmed,
    this.mealCategory,
  }) {
    if (!RegExp(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$').hasMatch(entryId)) {
      throw const FormatException('Geçersiz öğün kimliği.');
    }
    if (productName.trim().isEmpty || productName.length > 200) {
      throw const FormatException('Geçersiz ürün adı.');
    }
    if (!amount.isFinite || amount <= 0 || amount > 10000) {
      throw const FormatException('Geçersiz miktar.');
    }
    if (!confirmed) throw const FormatException('Kullanıcı onayı gerekli.');
    if (!MealEntry.isValidConsumedOnLocal(consumedOnLocal)) {
      throw const FormatException('Geçersiz tüketim günü.');
    }
    if (!recordedAtUtc.isUtc ||
        recordedAtUtc.year < 1 ||
        recordedAtUtc.year > 9999) {
      throw const FormatException('Geçersiz UTC zamanı.');
    }
  }

  factory ManualMealEntry.fromJson(Object? json) {
    if (json is! Map<String, Object?>) {
      throw const FormatException('Geçersiz manuel öğün.');
    }
    T field<T>(String key) {
      final value = json[key];
      if (value is! T) throw FormatException('Geçersiz alan: $key.');
      return value;
    }

    if (field<int>('schema_version') != 2 ||
        field<String>('source_type') != 'user_entered') {
      throw const FormatException('Desteklenmeyen manuel öğün türü.');
    }
    final unit = field<String>('amount_unit');
    final category = json['meal_category'];
    if (!ManualAmountUnit.values.any((value) => value.name == unit) ||
        (category != null &&
            (category is! String ||
                !MealCategory.values.any((value) => value.name == category)))) {
      throw const FormatException('Geçersiz birim veya kategori.');
    }
    final timestamp = field<String>('recorded_at_utc');
    final parsed = DateTime.tryParse(timestamp);
    if (parsed == null ||
        !timestamp.endsWith('Z') ||
        timestamp.length < 11 ||
        !MealEntry.isValidConsumedOnLocal(timestamp.substring(0, 10))) {
      throw const FormatException('Geçersiz UTC zamanı.');
    }
    return ManualMealEntry(
      entryId: field<String>('entry_id'),
      productName: field<String>('product_name'),
      amount: field<num>('amount').toDouble(),
      amountUnit: ManualAmountUnit.values.byName(unit),
      nutrients: ManualNutrients.fromJson(json['nutrients']),
      recordedAtUtc: parsed,
      consumedOnLocal: field<String>('consumed_on_local'),
      confirmed: field<bool>('confirmed'),
      mealCategory: category == null
          ? null
          : MealCategory.values.byName(category as String),
    );
  }

  @override
  final String entryId;
  final String productName;
  final double amount;
  final ManualAmountUnit amountUnit;
  @override
  final ManualNutrients nutrients;
  @override
  final DateTime recordedAtUtc;
  @override
  final String consumedOnLocal;
  final bool confirmed;
  final MealCategory? mealCategory;
  @override
  MealSourceType get sourceType => MealSourceType.userEntered;

  @override
  Map<String, Object?> toJson() => {
    'schema_version': 2,
    'source_type': 'user_entered',
    'entry_id': entryId,
    'product_name': productName,
    'amount': amount,
    'amount_unit': amountUnit.name,
    'nutrients': nutrients.toJson(),
    'recorded_at_utc': recordedAtUtc.toIso8601String(),
    'consumed_on_local': consumedOnLocal,
    'confirmed': confirmed,
    'meal_category': mealCategory?.name,
  };
}

final class ManualNutrients implements NutrientValues {
  ManualNutrients({
    this.energyKcal,
    this.proteinG,
    this.carbsTotalG,
    this.carbsAvailableG,
    this.fatG,
    this.fiberG,
  }) {
    for (final value in toJson().values) {
      if (value != null && (!value.isFinite || value < 0)) {
        throw const FormatException('Geçersiz besin değeri.');
      }
    }
  }

  factory ManualNutrients.fromJson(Object? json) {
    if (json is! Map<String, Object?>) {
      throw const FormatException('Geçersiz besin değerleri.');
    }
    double? read(String key) {
      if (!json.containsKey(key)) throw FormatException('Eksik alan: $key.');
      final value = json[key];
      if (value == null) return null;
      if (value is! num) throw FormatException('Geçersiz alan: $key.');
      return value.toDouble();
    }

    return ManualNutrients(
      energyKcal: read('energy_kcal'),
      proteinG: read('protein_g'),
      carbsTotalG: read('carbs_total_g'),
      carbsAvailableG: read('carbs_available_g'),
      fatG: read('fat_g'),
      fiberG: read('fiber_g'),
    );
  }

  @override
  final double? energyKcal;
  @override
  final double? proteinG;
  @override
  final double? carbsTotalG;
  @override
  final double? carbsAvailableG;
  @override
  final double? fatG;
  @override
  final double? fiberG;

  /// Values and both quantities must use the same declared reference unit.
  ManualNutrients forAmount({
    required double referenceAmount,
    required ManualAmountUnit referenceUnit,
    required double consumedAmount,
    required ManualAmountUnit consumedUnit,
  }) {
    if (referenceUnit != consumedUnit) {
      throw const FormatException('Farklı miktar birimleri dönüştürülemez.');
    }
    if (!referenceAmount.isFinite ||
        referenceAmount <= 0 ||
        !consumedAmount.isFinite ||
        consumedAmount <= 0) {
      throw const FormatException('Geçersiz referans veya tüketim miktarı.');
    }
    final factor = consumedAmount / referenceAmount;
    if (!factor.isFinite || factor <= 0) {
      throw const FormatException('Geçersiz porsiyon oranı.');
    }
    double? scale(double? value) => value == null ? null : value * factor;
    return ManualNutrients(
      energyKcal: scale(energyKcal),
      proteinG: scale(proteinG),
      carbsTotalG: scale(carbsTotalG),
      carbsAvailableG: scale(carbsAvailableG),
      fatG: scale(fatG),
      fiberG: scale(fiberG),
    );
  }

  Map<String, double?> toJson() => {
    'energy_kcal': energyKcal,
    'protein_g': proteinG,
    'carbs_total_g': carbsTotalG,
    'carbs_available_g': carbsAvailableG,
    'fat_g': fatG,
    'fiber_g': fiberG,
  };
}

/// An immutable snapshot of one confirmed portion.
final class MealEntry implements MealRecord {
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
    if (value.containsKey('source_type') &&
        value['source_type'] != 'verified_catalog') {
      _invalid('source_type');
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

  @override
  final String entryId;
  @override
  MealSourceType get sourceType => MealSourceType.verifiedCatalog;
  int get schemaVersion => currentSchemaVersion;
  final String foodId;

  /// Identifies the catalog nutrition profile for the food.
  final String profileId;
  final String foodNameTr;
  final String foodNameEn;
  final String profileNameTr;
  final String profileNameEn;
  final double portionG;
  @override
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
  @override
  final DateTime recordedAtUtc;
  @override
  final String consumedOnLocal;
  final MealCategory? mealCategory;

  @override
  Map<String, Object?> toJson() => {
    'entry_id': entryId,
    'schema_version': schemaVersion,
    'source_type': 'verified_catalog',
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
