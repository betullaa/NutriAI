import 'dart:async';

import 'package:flutter/material.dart';

import '../app/local_day.dart';
import '../app/nutrition_display.dart';
import '../models/daily_intake_summary.dart';
import '../services/meal_repository.dart';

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
      final meals = await widget.repository.readForDay(day);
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
        padding: const EdgeInsets.fromLTRB(16, 16, 16, 8),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              'Bugünkü tüketim',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            Text(turkishDay(_day)),
            const SizedBox(height: 8),
            if (_failed) ...[
              Semantics(
                liveRegion: true,
                child: const Text('Bugünkü tüketim yüklenemedi.'),
              ),
              Align(
                alignment: Alignment.centerLeft,
                child: TextButton(
                  onPressed: _load,
                  child: const Text('Tekrar dene'),
                ),
              ),
            ] else if (summary == null)
              Semantics(
                liveRegion: true,
                child: const Text('Bugünkü tüketim yükleniyor…'),
              )
            else if (summary.mealCount == 0)
              const Text('Öğün kaydedilmedi')
            else ...[
              Text('Kaydedilen öğün: ${summary.mealCount}'),
              _nutrient('Enerji', summary.energy, 'kcal'),
              _nutrient('Protein', summary.protein, 'g'),
              _nutrient('Toplam karbonhidrat', summary.totalCarbohydrate, 'g'),
              _nutrient('Yağ', summary.fat, 'g'),
              _nutrient('Lif', summary.fiber, 'g'),
              _nutrient(
                'Kullanılabilir karbonhidrat',
                summary.availableCarbohydrate,
                'g',
              ),
              if (summary.availableCarbohydrate.isPartial)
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

  Widget _nutrient(String label, NutrientTotal nutrient, String unit) {
    final display = formatNutrient(nutrient.total, unit);
    final partial = nutrient.isPartial ? ' · Kısmi toplam' : '';
    return Text('$label: $display$partial');
  }
}
