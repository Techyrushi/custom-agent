import { MessagesAnnotation, StateGraph, MemorySaver } from '@langchain/langgraph';
import readline from 'node:readline/promises';
import { ChatGroq } from "@langchain/groq"
import { ToolNode } from '@langchain/langgraph/prebuilt';
import { TavilySearch } from '@langchain/tavily';

const checkpointer = new MemorySaver();

const tool = new TavilySearch({
    maxResults: 3,
    topics: 'general',
});

const tools = [tool];
const toolNode = new ToolNode(tools)

const llm = new ChatGroq({
    model: "openai/gpt-oss-120b",
    temperature: 0,
    maxRetries: 2,
}).bindTools(tools);

async function callModel(state) {
    console.log('Model received messages...');
    const responses = await llm.invoke(state.messages);
    return { messages: [responses] };
}

function shouldContinue(state) {
    const lastMessage = state.messages[state.messages.length - 1];
    console.log('state:', state);
    if (lastMessage.tool_calls.length > 0) {
        console.log('Tool call detected, invoking tools...');
        return 'tools';
    }
    return '__end__';
}

const workflow = new StateGraph(MessagesAnnotation)
    .addNode('agent', callModel)
    .addNode('tools', toolNode)
    .addEdge('__start__', 'agent')
    .addEdge('tools', 'agent')
    .addConditionalEdges('agent', shouldContinue);

const app = workflow.compile({ checkpointer });

const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
});

async function main() {
    while (true) {
        const userInput = await rl.question('You:');
        console.log('You:', userInput);
        const response = await app.invoke({
            messages: [{ role: 'user', content: userInput }],
        }, 
        { configurable: { thread_id: '1' } });
        const LastMessage = response.messages[response.messages.length - 1];
        console.log('AI Agent:', LastMessage.content);
    }
    rl.close();
}

main();