import {
  MAX_PROMPT_ATTACHMENTS,
  getRemainingAttachmentSlots,
  appendLocalAttachments,
  getPromptAttachments,
  PromptAttachment,
} from '../utils/promptAttachments';

const firstPromptImage: PromptAttachment = {
  id: 'first-image',
  uri: 'file:///first-image.png',
  name: 'first-image.png',
  type: 'image',
};

const staleComposerAttachments = [firstPromptImage];
const queuedSecondPromptAttachments: PromptAttachment[] = [];

const secondPromptAttachments = getPromptAttachments(
  queuedSecondPromptAttachments,
  staleComposerAttachments,
);

if (secondPromptAttachments.length !== 0) {
  throw new Error('A queued prompt inherited attachments from the previous prompt.');
}

const queuedOwnImageSnapshot = [firstPromptImage];
const queuedOwnImage = getPromptAttachments(queuedOwnImageSnapshot, []);
if (queuedOwnImage.length !== 1 || queuedOwnImage[0] !== firstPromptImage) {
  throw new Error('A queued prompt did not retain its own attachment.');
}

if (queuedOwnImage === queuedOwnImageSnapshot) {
  throw new Error('Prompt attachments must be copied into an isolated snapshot.');
}

// Boundary checks for remaining attachment slots (max 5)
if (
  MAX_PROMPT_ATTACHMENTS !== 5
  || getRemainingAttachmentSlots(0) !== 5
  || getRemainingAttachmentSlots(4) !== 1
  || getRemainingAttachmentSlots(5) !== 0
  || getRemainingAttachmentSlots(7) !== 0
) {
  throw new Error('Remaining attachment slots did not match expected 5-item cap boundaries.');
}

// Multi-image pick (e.g. 3 images at once) preserves order and assigns unique IDs
const multiBatch = [
  { uri: 'file:///img-1.jpg', name: 'img-1.jpg', type: 'image' as const },
  { uri: 'file:///img-2.jpg', name: 'img-2.jpg', type: 'image' as const },
  { uri: 'file:///img-3.jpg', name: 'img-3.jpg', type: 'image' as const },
];
const batchResult = appendLocalAttachments([], multiBatch);
if (
  batchResult.added.length !== 3
  || batchResult.skippedCount !== 0
  || batchResult.next.length !== 3
  || batchResult.next.map((item) => item.name).join(',') !== 'img-1.jpg,img-2.jpg,img-3.jpg'
  || new Set(batchResult.next.map((item) => item.id)).size !== 3
) {
  throw new Error('Multi-image append failed to keep order or unique IDs.');
}

// Partial cap: 3 existing + 4 incoming -> keeps 2 (total 5), skippedCount === 2
const partialIncoming = [
  { uri: 'file:///img-4.jpg', name: 'img-4.jpg', type: 'image' as const },
  { uri: 'file:///img-5.jpg', name: 'img-5.jpg', type: 'image' as const },
  { uri: 'file:///img-6.jpg', name: 'img-6.jpg', type: 'image' as const },
  { uri: 'file:///img-7.jpg', name: 'img-7.jpg', type: 'image' as const },
];
const partialResult = appendLocalAttachments(batchResult.next, partialIncoming);
if (
  partialResult.added.length !== 2
  || partialResult.skippedCount !== 2
  || partialResult.next.length !== 5
  || partialResult.next.map((item) => item.name).join(',') !== 'img-1.jpg,img-2.jpg,img-3.jpg,img-4.jpg,img-5.jpg'
) {
  throw new Error('Partial attachment cap did not clamp to 5 items accurately.');
}

// Already at 5/5 -> rejects all incoming
const fullResult = appendLocalAttachments(partialResult.next, [
  { uri: 'file:///img-8.jpg', name: 'img-8.jpg', type: 'image' as const },
]);
if (
  fullResult.added.length !== 0
  || fullResult.skippedCount !== 1
  || fullResult.next.length !== 5
) {
  throw new Error('Full attachment list allowed exceeding the 5-item cap.');
}

console.log('✓ Prompt attachment multi-image & 5-item cap tests passed!');
