import 'dart:async';

import 'package:flutter/material.dart';

import '../app/local_day.dart';
import '../app/theme.dart';
import '../models/daily_intake_summary.dart';
import '../services/meal_repository.dart';
import 'design_components.dart';

class DailyIntakeCard extends StatefulWidget {
  const DailyIntakeCard({
    super.key,
    required this.repository,
    required this.now,
    required this.revision,
    required this.onOpenHistory,
  });

  final MealRepository repository;
  final DateTime Function() now;
  final int revision;
  final VoidCallback onOpenHistory;

  @override
  State<DailyIntakeCard> createState() => _DailyIntakeCardState();
}

class _DailyIntakeCardState extends State<DailyIntakeCard>
    with WidgetsBindingObserver {
  Timer? _dayTimer;
  int _requestId = 0;
  String? _pendingDay;
  late String _day;
  DailyIntakeSummary? _summary;
  bool _failed = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _load();
  }

  @override
  void didUpdateWidget(covariant DailyIntakeCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.revision != widget.revision ||
        !identical(oldWidget.repository, widget.repository) ||
        oldWidget.now != widget.now) {
      _load(replacePending: true);
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.resumed) _load();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _dayTimer?.cancel();
    super.dispose();
  }

  Future<void> _load({bool replacePending = false}) async {
    final now = widget.now().toLocal();
    final nextDay = DateTime(now.year, now.month, now.day + 1);
    _dayTimer?.cancel();
    _dayTimer = Timer(nextDay.difference(now), _load);

    final day = localDayKey(now);
    if (!replacePending && _pendingDay == day) return;
    final requestId = ++_requestId;
    _pendingDay = day;
    setState(() {
      _day = day;
      _summary = null;
      _failed = false;
    });
    try {
      final meals = await widget.repository.mealRecordsForDay(day);
      if (!_canApply(requestId, day)) return;
      final summary = DailyIntakeSummary.fromMeals(day, meals);
      setState(() => _summary = summary);
    } catch (_) {
      if (_canApply(requestId, day)) setState(() => _failed = true);
    } finally {
      if (requestId == _requestId) _pendingDay = null;
    }
  }

  bool _canApply(int requestId, String day) {
    if (!mounted || requestId != _requestId) return false;
    if (day == localDayKey(widget.now())) return true;
    _load();
    return false;
  }

  @override
  Widget build(BuildContext context) {
    final summary = _summary;
    return Card(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(
          NutriSpacing.md + NutriSpacing.xs,
          NutriSpacing.md + NutriSpacing.xs,
          NutriSpacing.md + NutriSpacing.xs,
          NutriSpacing.sm,
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            NutriSectionHeading(
              'Bugünkü tüketim',
              description: turkishDay(_day),
            ),
            const SizedBox(height: NutriSpacing.sm),
            if (_failed) ...[
              const NutriStatusMessage(
                status: NutriStatus.error,
                message: 'Bugünkü tüketim yüklenemedi.',
              ),
              Align(
                alignment: Alignment.centerLeft,
                child: TextButton(
                  onPressed: _load,
                  child: const Text('Tekrar dene'),
                ),
              ),
            ] else if (summary == null)
              const NutriStatusMessage(
                status: NutriStatus.loading,
                message: 'Bugünkü tüketim yükleniyor…',
              )
            else if (summary.mealCount == 0)
              const NutriStatusMessage(
                status: NutriStatus.empty,
                message: 'Öğün kaydedilmedi',
              )
            else ...[
              Text('Kaydedilen öğün: ${summary.mealCount}'),
              Padding(
                padding: const EdgeInsets.symmetric(vertical: NutriSpacing.sm),
                child: _nutrient(
                  'Enerji',
                  summary.energy,
                  'kcal',
                  emphasized: true,
                ),
              ),
              _buildNutrientTiles(summary),
              _nutrient(
                'Kullanılabilir karbonhidrat',
                summary.availableCarbohydrate,
                'g',
              ),
              if ([
                summary.energy,
                summary.protein,
                summary.totalCarbohydrate,
                summary.availableCarbohydrate,
                summary.fat,
                summary.fiber,
              ].any((total) => total.isPartial))
                const Text(
                  'Kısmi toplam, yalnızca değeri bilinen öğünleri içerir.',
                ),
            ],
            Align(
              alignment: Alignment.centerLeft,
              child: TextButton.icon(
                onPressed: widget.onOpenHistory,
                icon: const Icon(Icons.history),
                label: const Text('Beslenme geçmişi'),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildNutrientTiles(DailyIntakeSummary summary) {
    final scale = MediaQuery.textScalerOf(context).scale(14) / 14;
    return LayoutBuilder(
      builder: (context, constraints) {
        final columns = constraints.maxWidth >= 600 * scale
            ? 4
            : constraints.maxWidth >= 240 * scale
            ? 2
            : 1;
        final width =
            (constraints.maxWidth - NutriSpacing.sm * (columns - 1)) / columns;
        return Wrap(
          spacing: NutriSpacing.sm,
          runSpacing: NutriSpacing.sm,
          children: [
            for (final (label, nutrient) in [
              ('Protein', summary.protein),
              ('Toplam karbonhidrat', summary.totalCarbohydrate),
              ('Yağ', summary.fat),
              ('Lif', summary.fiber),
            ])
              SizedBox(
                width: width,
                child: Container(
                  constraints: const BoxConstraints(minHeight: 60),
                  alignment: AlignmentDirectional.centerStart,
                  decoration: BoxDecoration(
                    color: NutriColors.surfaceVariant,
                    borderRadius: NutriRadius.mdAll,
                  ),
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      horizontal: NutriSpacing.sm,
                      vertical: NutriSpacing.xs,
                    ),
                    child: _nutrient(label, nutrient, 'g'),
                  ),
                ),
              ),
          ],
        );
      },
    );
  }

  Widget _nutrient(
    String label,
    NutrientTotal nutrient,
    String unit, {
    bool emphasized = false,
  }) => NutrientValueLine(
    label: label,
    value: nutrient.total,
    unit: unit,
    isPartial: nutrient.isPartial,
    emphasized: emphasized,
  );
}
