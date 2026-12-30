import { getMediaType, resolveMediaUrl } from '../utils/mediaUrl';

const assertEqual = (actual: string, expected: string, label: string) => {
  if (actual !== expected) {
    throw new Error(`${label}: expected "${expected}", got "${actual}"`);
  }
};

const baseUrl = 'https://host.example.com';

// 1. Windows file:///C:/... host path rewrites to extension-preserving /api/media endpoint
assertEqual(
  resolveMediaUrl(
    'file:///C:/Users/PC/.gemini/kookai-cli/brain/temp_x/media__1.jpg',
    baseUrl,
  ),
  'https://host.example.com/api/media/media__1.jpg?path=C%3A%2FUsers%2FPC%2F.gemini%2Fkookai-cli%2Fbrain%2Ftemp_x%2Fmedia__1.jpg',
  'Windows file:/// URI rewrite',
);

// 2. Raw Windows backslash path rewrites with proper filename extraction
assertEqual(
  resolveMediaUrl(
    'C:\\Users\\PC\\.gemini\\antigravity-cli\\brain\\cid\\media__2.png',
    baseUrl,
  ),
  'https://host.example.com/api/media/media__2.png?path=C%3A%5CUsers%5CPC%5C.gemini%5Cantigravity-cli%5Cbrain%5Ccid%5Cmedia__2.png',
  'Windows raw backslash path rewrite',
);

// 3. Legacy extensionless /api/media?path=... upgrades with Windows-encoded path
assertEqual(
  resolveMediaUrl('/api/media?path=C%3A%5CUsers%5CPC%5Cmedia__3.jpg', baseUrl),
  'https://host.example.com/api/media/media__3.jpg?path=C%3A%5CUsers%5CPC%5Cmedia__3.jpg',
  'Legacy extensionless Windows /api/media upgrade',
);

// 4. Relative extension-preserving /api/media/<name>?path=... prepends baseUrl
assertEqual(
  resolveMediaUrl('/api/media/media__4.jpg?path=C%3A%2FUsers%2FPC%2Fmedia__4.jpg', baseUrl),
  'https://host.example.com/api/media/media__4.jpg?path=C%3A%2FUsers%2FPC%2Fmedia__4.jpg',
  'Relative extension-preserving /api/media URL',
);

// 5. Mobile-local Android/iOS URIs stay untouched
assertEqual(
  resolveMediaUrl('file:///data/user/0/com.kookai.app/cache/ImagePicker/a.jpg?type=image', baseUrl),
  'file:///data/user/0/com.kookai.app/cache/ImagePicker/a.jpg?type=image',
  'Android ImagePicker URI untouched',
);
assertEqual(
  resolveMediaUrl('content://media/external/images/media/1', baseUrl),
  'content://media/external/images/media/1',
  'Android content URI untouched',
);

// 6. getMediaType classifies Windows-encoded /api/media URLs and .heic/.heif as image
assertEqual(
  getMediaType('https://host.example.com/api/media/media__3.jpg?path=C%3A%5CUsers%5CPC%5Cmedia__3.jpg'),
  'image',
  'getMediaType Windows jpg',
);
assertEqual(
  getMediaType('https://host.example.com/api/media/photo.heic?path=C%3A%2Fphoto.heic'),
  'image',
  'getMediaType heic',
);
assertEqual(
  getMediaType('https://host.example.com/api/media/photo.heif?path=C%3A%2Fphoto.heif'),
  'image',
  'getMediaType heif',
);

// 7. getMediaType classifies Windows-encoded WAV and OPUS /api/media URLs as audio
assertEqual(
  getMediaType('https://host.example.com/api/media/realistic-car-demo.wav?path=D%3A%5CGemini%5CProject%5CTornRacing%5Cpreviews%5Crealistic-car-demo.wav'),
  'audio',
  'getMediaType Windows wav',
);
assertEqual(
  getMediaType('https://host.example.com/api/media/voice.opus?path=C%3A%2Fvoice.opus'),
  'audio',
  'getMediaType opus',
);

console.log('All mediaUrl tests passed.');
