import type {
  ExecutableCode,
  CodeExecutionResult,
} from '@google/generative-ai';
import type { MessageContentComplex } from '@/types';

export function formatExecutableCode({
  language,
  code,
}: ExecutableCode): string {
  return `\n\`\`\`${language}\n${code}\n\`\`\`\n`;
}

export function formatCodeExecutionResult({
  output,
}: CodeExecutionResult): string {
  return `\n\`\`\`\n${output}\n\`\`\`\n`;
}

function isCodeExecutionPart(part: MessageContentComplex): boolean {
  return (
    part.type === 'executableCode' ||
    part.type === 'codeExecutionResult' ||
    (part.type == null && 'inlineData' in part)
  );
}

/** Renders Gemini code execution parts as markdown text; generated files are dropped. */
export function toCodeExecutionDisplayContent(
  content: MessageContentComplex[]
): MessageContentComplex[] | undefined {
  if (!content.some(isCodeExecutionPart)) {
    return undefined;
  }
  return content.flatMap((part): MessageContentComplex[] => {
    if (part.type === 'executableCode') {
      return [
        { type: 'text', text: formatExecutableCode(part.executableCode) },
      ];
    }
    if (part.type === 'codeExecutionResult') {
      return [
        {
          type: 'text',
          text: formatCodeExecutionResult(part.codeExecutionResult),
        },
      ];
    }
    return isCodeExecutionPart(part) ? [] : [part];
  });
}
