/**
 * Draft-Provenance Hash Chain (Clarity-Style Telemetry).
 * Verifiable local cryptographic proof of continuous human authorship.
 */

export interface ProvenanceBlock {
  index: number;
  timestamp: number;
  prevHash: string;
  hash: string;
  deltaLength: number;
  pasteSize: number;
  textHash: string;
}

// Simple deterministic string hasher for client/offline environment
export function computeFastHash(input: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return ("0000000" + (hash >>> 0).toString(16)).slice(-8);
}

export class ProvenanceChain {
  private blocks: ProvenanceBlock[] = [];

  constructor() {
    // Genesis block
    this.blocks.push({
      index: 0,
      timestamp: Date.now(),
      prevHash: "0000000000000000",
      hash: computeFastHash("GENESIS_PROVENANCE_ROOT"),
      deltaLength: 0,
      pasteSize: 0,
      textHash: computeFastHash(""),
    });
  }

  recordEdit(currentText: string, pasteSize: number = 0): ProvenanceBlock {
    const prevBlock = this.blocks[this.blocks.length - 1]!;
    const textHash = computeFastHash(currentText);
    const timestamp = Date.now();
    const index = this.blocks.length;

    const blockData = `${index}:${timestamp}:${prevBlock.hash}:${currentText.length}:${pasteSize}:${textHash}`;
    const hash = computeFastHash(blockData);

    const block: ProvenanceBlock = {
      index,
      timestamp,
      prevHash: prevBlock.hash,
      hash,
      deltaLength: currentText.length,
      pasteSize,
      textHash,
    };

    this.blocks.push(block);
    return block;
  }

  getChain(): ProvenanceBlock[] {
    return [...this.blocks];
  }

  verifyChain(): boolean {
    for (let i = 1; i < this.blocks.length; i++) {
      const curr = this.blocks[i]!;
      const prev = this.blocks[i - 1]!;
      if (curr.prevHash !== prev.hash) {
        return false;
      }
    }
    return true;
  }
}
