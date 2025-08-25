import { tool } from '@langchain/core/tools';
import { z } from 'zod';
import { ChatGoogleGenerativeAI } from '@langchain/google-genai';
import { MessagesAnnotation, StateGraph } from '@langchain/langgraph';
import { ToolMessage } from '@langchain/core/messages';
import { config } from 'dotenv';

config();

const llm = new ChatGoogleGenerativeAI({
  model: 'gemini-2.5-flash', // or 'gemini-pro', etc.
  apiKey: process.env.GEMINI_API_KEY, // loaded from .env
});

const multiply = tool(
  async ({ a, b }) => a * b,
  {
    name: 'multiply',
    description: 'multiply two numbers',
    schema: z.object({
      a: z.number().describe('the first number'),
      b: z.number().describe('the second number'),
    }),
  }
);

const add = tool(
  async ({ a, b }) => a + b,
  {
    name: 'add',
    description: 'add two numbers',
    schema: z.object({
      a: z.number().describe('the first number'),
      b: z.number().describe('the second number'),
    }),
  }
);

const subtract = tool(
  async ({ a, b }) => a - b,
  {
    name: 'subtract',
    description: 'subtract two numbers',
    schema: z.object({
      a: z.number().describe('the first number'),
      b: z.number().describe('the second number'),
    }),
  }
);

const divide = tool(
  async ({ a, b }) => a / b,
  {
    name: 'divide',
    description: 'divide two numbers',
    schema: z.object({
      a: z.number().describe('the first number'),
      b: z.number().describe('the second number'),
    }),
  }
);

const tools = [multiply, add, subtract, divide];
const toolsByName = Object.fromEntries(tools.map((t) => [t.name, t]));
const llmWithTools = llm.bindTools(tools);

async function llmCall(state) {
  const result = await llmWithTools.invoke([
    { role: 'system', content: 'You are a helpful assistant for arithmetic.' },
    ...state.messages,
  ]);
  return { messages: [result] };
}

async function toolNode(state) {
  const results = [];
  const last = state.messages.at(-1);
  if (last?.tool_calls?.length) {
    for (const call of last.tool_calls) {
      const tool = toolsByName[call.name];
      const obs = await tool.invoke(call.args);
      results.push(new ToolMessage({
        content: obs.toString(),
        tool_call_id: call.id,
      }));
    }
  }
  return { messages: results };
}

function shouldContinue(state) {
  const last = state.messages.at(-1);
  return last?.tool_calls?.length ? 'Action' : '__end__';
}

const agentBuilder = new StateGraph(MessagesAnnotation)
  .addNode('llmCall', llmCall)
  .addNode('tools', toolNode)
  .addEdge('__start__', 'llmCall')
  .addConditionalEdges('llmCall', shouldContinue, { Action: 'tools', __end__: '__end__' })
  .addEdge('tools', 'llmCall')
  .compile();

 (async () => {
  const result = await agentBuilder.invoke({ messages: [{ role: 'user', content: 'Add 3 and 4' }] });
  console.log(result.messages);
});
