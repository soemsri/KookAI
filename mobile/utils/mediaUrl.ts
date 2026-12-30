export type MediaKind = 'image' | 'video' | 'audio' | 'document';

export const getMediaType = (url: string): MediaKind => {
  if (url.includes('type=image')) return 'image';
  if (url.includes('type=video')) return 'video';
  if (url.includes('type=audio')) return 'audio';
  if (url.includes('type=document')) return 'document';

  // Parse path parameter if it exists to extract correct extension
  let targetUrl = url;
  if (url.includes('path=')) {
    const match = url.match(/[?&]path=([^&]+)/);
    if (match && match[1]) {
      try {
        targetUrl = decodeURIComponent(match[1]);
      } catch {
        targetUrl = match[1];
      }
    }
  }

  const ext = targetUrl.split('.').pop()?.split('?')[0]?.split('&')[0]?.toLowerCase();
  if (['png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp', 'heic', 'heif'].includes(ext || '')) {
    return 'image';
  }
  if (['mp4', 'mov', 'm4v', '3gp', 'avi', 'mkv', 'webm'].includes(ext || '')) {
    return 'video';
  }
  if (['mp3', 'm4a', 'wav', 'aac', 'ogg', 'oga', 'opus', 'flac', 'weba'].includes(ext || '')) {
    return 'audio';
  }
  return 'document';
};

/**
 * Resolve a Markdown media destination returned by a host-side tool.
 *
 * AiPASS (and host-side KookAI uploads on POSIX or Windows) can return an
 * absolute host path such as `/root/Desktop/.../image.png` or
 * `file:///C:/Users/PC/.gemini/kookai-cli/brain/.../media__123.jpg`. That path
 * is on the paired computer, not on the mobile device, so it must be routed
 * through the authenticated host media endpoint. Mobile-local `file:///data/...`,
 * `file:///storage/...`, and `content://` URIs are intentionally left untouched.
 */
export const resolveMediaUrl = (destination: string, baseUrl: string): string => {
  let value = (destination || '').trim();

  // Markdown permits angle brackets around destinations containing spaces.
  if (value.startsWith('<') && value.endsWith('>')) {
    value = value.slice(1, -1).trim();
  }

  const isPosixServerFileUri = value.startsWith('file:///') &&
    /^\/(?:root|home|opt|var|tmp|mnt|srv|workspace|Users)\//i.test(
      value.slice('file://'.length),
    );
  const isPosixAbsoluteServerPath = /^\/(?:root|home|opt|var|tmp|mnt|srv|workspace|Users)\//i.test(value);
  const windowsPathMatch = value.match(/^(?:file:\/\/\/?)?([a-zA-Z]:[\\/].+)$/);

  if (isPosixServerFileUri || isPosixAbsoluteServerPath || windowsPathMatch) {
    let serverPath = windowsPathMatch
      ? windowsPathMatch[1]
      : (isPosixServerFileUri ? value.slice('file://'.length) : value);
    try {
      serverPath = decodeURIComponent(serverPath);
    } catch {
      // Keep the original path when a model returns an invalid escape.
    }
    if (!baseUrl) return value;
    const filename = serverPath.split(/[\\/]/).pop() || 'media';
    return `${baseUrl}/api/media/${encodeURIComponent(filename)}?path=${encodeURIComponent(serverPath)}`;
  }

  // Upgrade older saved media links to the extension-preserving endpoint.
  // expo-video on Android may otherwise reduce an extensionless endpoint to
  // `/video.mp4`, dropping the authenticated API path and returning a 404.
  if (value.startsWith('/api/media?')) {
    const pathMatch = value.match(/[?&]path=([^&]+)/);
    if (pathMatch?.[1]) {
      try {
        const filename = decodeURIComponent(pathMatch[1]).split(/[\\/]/).pop();
        if (filename) {
          value = value.replace('/api/media?', `/api/media/${encodeURIComponent(filename)}?`);
        }
      } catch {
        // Keep the original endpoint if the saved path contains bad escaping.
      }
    }
  }

  if (value.startsWith('/api/')) {
    return baseUrl ? `${baseUrl}${value}` : value;
  }

  return value;
};
