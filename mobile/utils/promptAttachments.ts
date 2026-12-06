export const MAX_PROMPT_ATTACHMENTS = 5;

export interface PromptAttachment {
  id: string;
  uri: string;
  name: string;
  type: 'image' | 'video' | 'document' | 'audio';
}

export const getRemainingAttachmentSlots = (
  currentCount: number,
  maxAttachments: number = MAX_PROMPT_ATTACHMENTS,
): number => Math.max(0, maxAttachments - Math.max(0, currentCount));

export const appendLocalAttachments = (
  current: readonly PromptAttachment[],
  incoming: readonly Omit<PromptAttachment, 'id'>[],
  maxAttachments: number = MAX_PROMPT_ATTACHMENTS,
): {
  next: PromptAttachment[];
  added: PromptAttachment[];
  skippedCount: number;
} => {
  const remaining = getRemainingAttachmentSlots(current.length, maxAttachments);
  const now = Date.now();
  const added: PromptAttachment[] = incoming.slice(0, remaining).map((item, index) => ({
    ...item,
    id: `local_${now}_${index}_${Math.random().toString(36).substring(2, 9)}`,
  }));
  return {
    next: [...current, ...added],
    added,
    skippedCount: Math.max(0, incoming.length - added.length),
  };
};

export const getPromptAttachments = (
  queuedAttachments: readonly PromptAttachment[] | undefined,
  composerAttachments: readonly PromptAttachment[],
): PromptAttachment[] => [...(queuedAttachments ?? composerAttachments)];
