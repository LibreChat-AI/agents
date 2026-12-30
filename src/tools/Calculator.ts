import { Tool } from '@langchain/core/tools';
import type { MathNode } from 'mathjs';
import { requireLazyModule } from '@/lazyRequire';

/** mathjs costs ~150ms of module init; a calculator that is never invoked never pays it. */
let math: typeof import('mathjs') | undefined;
const loadMath = (): typeof import('mathjs') =>
  (math ??= requireLazyModule<typeof import('mathjs')>('mathjs'));

// Bound parser work and evaluation depth on the server's event loop, independent of configuration.
// It leaves room to add up a long column of numbers.
const MAX_EXPRESSION_LENGTH = 4096;
// 170! is the largest factorial representable as a finite JavaScript number.
const MAX_FACTORIAL_INPUT = 170;
const INVALID_EXPRESSION = 'I don\'t know how to do that.';

function factorial(value: number): number {
  if (!Number.isInteger(value) || value < 0 || value > MAX_FACTORIAL_INPUT) {
    throw new Error('Unsupported factorial input');
  }
  let result = 1;
  for (let factor = 2; factor <= value; factor++) result *= factor;
  return result;
}

const unaryOperators = new Map<string, (value: number) => number>([
  ['unaryPlus', (value): number => value],
  ['unaryMinus', (value): number => -value],
  ['factorial', factorial],
]);

const sum = (...values: number[]): number =>
  values.reduce((total, value) => total + value, 0);

const listFunctions = new Map<string, (...values: number[]) => number>([
  ['min', Math.min],
  ['max', Math.max],
  ['sum', sum],
  ['mean', (...values): number => sum(...values) / values.length],
]);

const unaryFunctions = new Map<string, (value: number) => number>([
  ['abs', Math.abs],
  ['acos', Math.acos],
  ['asin', Math.asin],
  ['atan', Math.atan],
  ['cbrt', Math.cbrt],
  ['ceil', Math.ceil],
  ['cos', Math.cos],
  ['exp', Math.exp],
  ['factorial', factorial],
  ['fix', Math.trunc],
  ['floor', Math.floor],
  ['ln', Math.log],
  ['log', Math.log],
  ['log10', Math.log10],
  ['log2', Math.log2],
  // Halves go away from zero, unlike with Math.round.
  ['round', (value): number => loadMath().round(value)],
  ['sign', Math.sign],
  ['sin', Math.sin],
  ['sqrt', Math.sqrt],
  ['tan', Math.tan],
]);

function modulo(left: number, right: number): number {
  const remainder = left % right;
  return remainder !== 0 && remainder < 0 !== right < 0
    ? remainder + right
    : remainder;
}

const binaryOperators = new Map<
  string,
  (left: number, right: number) => number
    >([
      ['add', (left, right): number => left + right],
      ['subtract', (left, right): number => left - right],
      ['multiply', (left, right): number => left * right],
      ['divide', (left, right): number => left / right],
      ['pow', (left, right): number => left ** right],
      ['mod', modulo],
    ]);

const binaryFunctions = new Map<
  string,
  (left: number, right: number) => number
    >([
      ['log', (value, base): number => Math.log(value) / Math.log(base)],
      ['mod', modulo],
      ['pow', (base, exponent): number => base ** exponent],
      ['round', (value, decimals): number => loadMath().round(value, decimals)],
    ]);

function evaluateExpression(root: MathNode): number {
  // Relative percentages reuse the left operand by reference. Evaluate each node once.
  const values = new Map<MathNode, number>();
  const evaluate = (node: MathNode): number => {
    const cached = values.get(node);
    if (cached !== undefined) return cached;
    const value = evaluateNumber(node, evaluate);
    values.set(node, value);
    return value;
  };
  return evaluate(root);
}

function evaluateNumber(
  node: MathNode,
  evaluate: (node: MathNode) => number
): number {
  const {
    isConstantNode,
    isFunctionNode,
    isOperatorNode,
    isParenthesisNode,
    isSymbolNode,
  } = loadMath();
  if (isConstantNode(node) && typeof node.value === 'number') return node.value;
  if (isParenthesisNode(node)) return evaluate(node.content);
  if (isSymbolNode(node)) {
    if (node.name === 'pi') return Math.PI;
    if (node.name === 'e') return Math.E;
  }
  if (isOperatorNode(node)) {
    const unary = unaryOperators.get(node.fn);
    if (node.args.length === 1 && unary != null) {
      return unary(evaluate(node.args[0]));
    }
    const binary = binaryOperators.get(node.fn);
    if (node.args.length === 2 && binary != null) {
      return binary(evaluate(node.args[0]), evaluate(node.args[1]));
    }
  }
  if (isFunctionNode(node) && isSymbolNode(node.fn)) {
    const operation = unaryFunctions.get(node.fn.name);
    if (node.args.length === 1 && operation != null) {
      return operation(evaluate(node.args[0]));
    }
    const pair = binaryFunctions.get(node.fn.name);
    if (node.args.length === 2 && pair != null) {
      return pair(evaluate(node.args[0]), evaluate(node.args[1]));
    }
    const list = listFunctions.get(node.fn.name);
    if (node.args.length > 0 && list != null) {
      return list(...node.args.map(evaluate));
    }
  }
  throw new Error('Unsupported calculator expression');
}

export const CalculatorToolName = 'calculator';

export const CalculatorToolDescription =
  'Useful for getting the result of a math expression. The input to this tool should be a valid mathematical expression that could be executed by a simple calculator.';

export const CalculatorSchema = {
  type: 'object',
  properties: {
    input: {
      type: 'string',
      description: 'A valid mathematical expression to evaluate',
    },
  },
  required: ['input'],
} as const;

export const CalculatorToolDefinition = {
  name: CalculatorToolName,
  description: CalculatorToolDescription,
  schema: CalculatorSchema,
} as const;

/** Evaluates plain arithmetic: numbers, `pi`, `e`, operators and a fixed list of functions. */
export class Calculator extends Tool {
  static lc_name(): string {
    return 'Calculator';
  }

  get lc_namespace(): string[] {
    return [...super.lc_namespace, 'calculator'];
  }

  name = CalculatorToolName;

  async _call(input: string): Promise<string> {
    if (
      typeof input !== 'string' ||
      input.length > MAX_EXPRESSION_LENGTH ||
      !/^[\da-zA-Z.+*/%^!(), \t-]+$/.test(input)
    ) {
      return INVALID_EXPRESSION;
    }
    try {
      // Use mathjs only for syntax. Interpret an allowlist of scalar AST nodes with native math.
      const result = evaluateExpression(loadMath().parse(input));
      return Number.isFinite(result) ? String(result) : INVALID_EXPRESSION;
    } catch {
      return INVALID_EXPRESSION;
    }
  }

  description = CalculatorToolDescription;
}
