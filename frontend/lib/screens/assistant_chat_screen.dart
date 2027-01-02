import 'package:flutter/material.dart';

import '../app/chat_limits.dart';
import '../app/theme.dart';
import '../widgets/design_components.dart';
import 'home_overview.dart';

class AssistantChatScreen extends StatelessWidget {
  const AssistantChatScreen({
    super.key,
    required this.controller,
    required this.scrollController,
    required this.messages,
    required this.isSending,
    required this.error,
    required this.onSend,
    required this.onClear,
  });

  final TextEditingController controller;
  final ScrollController scrollController;
  final List<Map<String, String>> messages;
  final bool isSending;
  final String? error;
  final VoidCallback onSend;
  final VoidCallback onClear;

  static const _questions = [
    'Besin etiketi nasıl okunur?',
    'Lif nedir?',
    'Protein ne işe yarar?',
  ];
  static const _safetyNotice =
      'Yanıtlar yapay zekâ tarafından üretilir; tıbbi tavsiye yerine geçmez.';

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final textScale = MediaQuery.textScalerOf(context).scale(16) / 16;
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: NutriSpacing.md),
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(
            maxWidth: HomeOverview.maxContentWidth,
          ),
          child: LayoutBuilder(
            builder: (context, constraints) {
              final compact =
                  constraints.maxHeight < 330 * textScale ||
                  constraints.maxWidth < 300 * textScale;
              return Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  if (!compact) _header(context, theme, compact: false),
                  Expanded(child: _conversation(theme, headerInList: compact)),
                  _composer(theme, compact: compact),
                ],
              );
            },
          ),
        ),
      ),
    );
  }

  Widget _header(
    BuildContext context,
    ThemeData theme, {
    required bool compact,
  }) => Padding(
    padding: EdgeInsets.symmetric(
      vertical: compact ? NutriSpacing.xs : NutriSpacing.md,
    ),
    child: Row(
      children: [
        ExcludeSemantics(
          child: CircleAvatar(
            radius: compact ? 18 : 24,
            backgroundColor: theme.colorScheme.primaryContainer,
            foregroundColor: theme.colorScheme.onPrimaryContainer,
            child: const Icon(Icons.smart_toy_rounded),
          ),
        ),
        const SizedBox(width: NutriSpacing.sm),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Semantics(
                header: true,
                child: Text(
                  'NutriAI Asistan',
                  style: compact
                      ? theme.textTheme.titleMedium
                      : theme.textTheme.headlineLarge,
                ),
              ),
              Text(
                'Yerel yapay zekâ · Ollama',
                style: theme.textTheme.bodySmall,
              ),
            ],
          ),
        ),
        IconButton(
          key: const ValueKey('chat-clear'),
          icon: const Icon(Icons.delete_outline_rounded),
          tooltip: 'Sohbeti temizle',
          onPressed: onClear,
        ),
        IconButton(
          icon: const Icon(Icons.info_outline_rounded),
          tooltip: 'Tıbbi tavsiye uyarısı',
          onPressed: () => showDialog<void>(
            context: context,
            builder: (context) => AlertDialog(
              title: const Text('Tıbbi tavsiye uyarısı'),
              content: const Text(_safetyNotice),
              scrollable: true,
              actions: [
                TextButton(
                  onPressed: () => Navigator.pop(context),
                  child: const Text('Kapat'),
                ),
              ],
            ),
          ),
        ),
      ],
    ),
  );

  Widget _conversation(ThemeData theme, {required bool headerInList}) {
    final showWelcome = messages.isEmpty && !isSending;
    final errorMessage = error;
    final messageCount = showWelcome ? 1 : messages.length;
    final headerCount = headerInList ? 1 : 0;
    return ListView.builder(
      controller: scrollController,
      padding: const EdgeInsets.only(bottom: NutriSpacing.sm),
      itemCount:
          headerCount +
          messageCount +
          (isSending || errorMessage != null ? 1 : 0),
      itemBuilder: (context, index) {
        if (headerInList && index == 0) {
          return _header(context, theme, compact: true);
        }
        final messageIndex = index - headerCount;
        if (messageIndex < messageCount) {
          return showWelcome
              ? _welcome(theme)
              : _bubble(theme, messages[messageIndex]);
        }
        return Card(
          child: Padding(
            padding: const EdgeInsets.all(NutriSpacing.md),
            child: isSending
                ? const NutriStatusMessage(
                    status: NutriStatus.loading,
                    message: 'NutriAI yanıt hazırlıyor...',
                  )
                : NutriStatusMessage(
                    status: NutriStatus.error,
                    message: errorMessage!,
                  ),
          ),
        );
      },
    );
  }

  Widget _welcome(ThemeData theme) => Card(
    child: Padding(
      padding: const EdgeInsets.all(NutriSpacing.md),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          const NutriSectionHeading(
            'Merhaba! 👋',
            description: 'Beslenme ve yemeklerle ilgili merak ettiklerini sor.',
          ),
          const SizedBox(height: NutriSpacing.md),
          Wrap(
            spacing: NutriSpacing.sm,
            runSpacing: NutriSpacing.sm,
            children: [
              for (final question in _questions)
                OutlinedButton(
                  onPressed: () => controller.value = TextEditingValue(
                    text: question,
                    selection: TextSelection.collapsed(offset: question.length),
                  ),
                  child: Text(question),
                ),
            ],
          ),
          const SizedBox(height: NutriSpacing.md),
          Text(_safetyNotice, style: theme.textTheme.bodySmall),
        ],
      ),
    ),
  );

  Widget _bubble(ThemeData theme, Map<String, String> message) {
    final fromUser = message['role'] == 'user';
    final colors = theme.colorScheme;
    final foreground = fromUser ? colors.onPrimary : colors.onSurface;
    return Align(
      alignment: fromUser ? Alignment.centerRight : Alignment.centerLeft,
      child: ConstrainedBox(
        constraints: BoxConstraints(maxWidth: fromUser ? 580 : 680),
        child: Container(
          margin: const EdgeInsets.only(bottom: NutriSpacing.sm),
          padding: const EdgeInsets.all(NutriSpacing.md),
          decoration: BoxDecoration(
            color: fromUser ? colors.primary : colors.surface,
            borderRadius: NutriRadius.lgAll,
            border: fromUser ? null : Border.all(color: NutriColors.border),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                fromUser ? 'Sen' : 'NutriAI',
                style: theme.textTheme.labelMedium?.copyWith(
                  color: fromUser ? colors.onPrimary : colors.primary,
                ),
              ),
              const SizedBox(height: NutriSpacing.xs),
              Semantics(
                liveRegion: !fromUser,
                child: SelectableText(
                  message['content'] ?? '',
                  style: theme.textTheme.bodyMedium?.copyWith(
                    color: foreground,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _composer(ThemeData theme, {required bool compact}) {
    final colors = theme.colorScheme;
    return Card(
      key: const ValueKey('chat-composer'),
      margin: const EdgeInsets.only(bottom: NutriSpacing.xs),
      child: Padding(
        padding: const EdgeInsets.all(NutriSpacing.sm),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.end,
          children: [
            Expanded(
              child: TextField(
                controller: controller,
                minLines: 1,
                maxLines: compact ? 2 : 4,
                maxLength: chatMessageMax,
                textCapitalization: TextCapitalization.sentences,
                textInputAction: TextInputAction.send,
                onSubmitted: (_) => onSend(),
                style: theme.textTheme.bodyMedium,
                decoration: InputDecoration(
                  hintText: 'Mesajını yaz...',
                  counterText: '',
                  isDense: compact,
                  contentPadding: compact
                      ? const EdgeInsets.all(NutriSpacing.sm)
                      : null,
                ),
              ),
            ),
            const SizedBox(width: NutriSpacing.sm),
            ValueListenableBuilder(
              valueListenable: controller,
              builder: (context, input, child) => IconButton.filled(
                key: const ValueKey('chat-send'),
                tooltip: 'Mesaj gönder',
                style: IconButton.styleFrom(
                  backgroundColor: colors.secondary,
                  foregroundColor: colors.onSecondary,
                ),
                onPressed: isSending || input.text.trim().isEmpty
                    ? null
                    : onSend,
                icon: const Icon(Icons.send_rounded),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
