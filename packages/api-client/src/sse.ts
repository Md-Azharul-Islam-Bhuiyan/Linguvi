/**
 * Platform-injectable SSE transport supporting standard window.fetch and expo/fetch.
 */

export type FetchFunction = (input: string, init?: RequestInit) => Promise<Response>;

export interface SSETransportOptions {
  customFetch?: FetchFunction;
}

export async function* streamSSEEvents(
  url: string,
  options: RequestInit,
  customFetch?: FetchFunction
): AsyncGenerator<string, void, unknown> {
  const fetchFn: FetchFunction = (targetUrl: string, init?: RequestInit) => {
    const targetThis = typeof window !== "undefined" ? window : globalThis;
    if (customFetch) {
      return customFetch.call(targetThis, targetUrl, init);
    }
    if (typeof window !== "undefined" && typeof window.fetch === "function") {
      return window.fetch.call(window, targetUrl, init);
    }
    return globalThis.fetch(targetUrl, init);
  };
  const response = await fetchFn(url, {
    ...options,
    headers: {
      Accept: "text/event-stream",
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });

  if (!response.ok) {
    throw new Error(`SSE request failed: ${response.status} ${response.statusText}`);
  }

  if (!response.body) {
    throw new Error("ReadableStream not supported by transport.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n\n");
    buffer = lines.pop() || "";

    for (const chunk of lines) {
      const match = chunk.match(/^data:\s*(.*)$/m);
      if (match && match[1]) {
        const rawData = match[1].trim();
        if (rawData === "[DONE]") {
          return;
        }
        try {
          const parsed = JSON.parse(rawData);
          if (parsed.delta) {
            yield parsed.delta;
          } else {
            yield rawData;
          }
        } catch {
          yield rawData;
        }
      }
    }
  }
}
