// Package openai implements the model.LLM interface for OpenAI-compatible APIs.
// This allows ADK Go agents to use any OpenAI-compatible endpoint, including
// LiteLLM, Ollama, LocalAI, and others.
package openai

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"

	openai "github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/shared"
	"google.golang.org/adk/model"
	"google.golang.org/genai"
)

// openaiModel implements the model.LLM interface using the OpenAI API.
type openaiModel struct {
	modelName string
	client    openai.Client
}

// NewModel creates a new OpenAI-compatible model adapter for ADK.
// The client automatically reads OPENAI_API_KEY and OPENAI_BASE_URL from the environment.
//
// Example:
//
//	model := openai.NewModel("gpt-4")
//	// or with LiteLLM:
//	// export OPENAI_BASE_URL="http://litellm-proxy:8000/v1"
//	// export OPENAI_API_KEY="sk-your-key"
//	model := openai.NewModel("gemini-2.5-pro")
func NewModel(modelName string) model.LLM {
	return &openaiModel{
		modelName: modelName,
		client:    openai.NewClient(),
	}
}

// Name returns the model name.
func (m *openaiModel) Name() string {
	return m.modelName
}

// GenerateContent implements the model.LLM interface.
// Converts ADK requests to OpenAI format, calls the API, and converts responses back.
func (m *openaiModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	// Note: We implement streaming by calling the non-streaming API and yielding a single response
	// A more complete implementation would use the OpenAI streaming API
	return func(yield func(*model.LLMResponse, error) bool) {
		resp, err := m.generate(ctx, req)
		yield(resp, err)
	}
}

// generate performs the actual API call (non-streaming).
func (m *openaiModel) generate(ctx context.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
	// Convert ADK request to OpenAI format
	messages, err := m.convertToOpenAIMessages(req)
	if err != nil {
		return nil, fmt.Errorf("failed to convert messages: %w", err)
	}

	// Build OpenAI request params
	params := openai.ChatCompletionNewParams{
		Messages: messages,
		Model:    shared.ChatModel(m.modelName),
	}

	// Apply configuration
	if req.Config != nil {
		if req.Config.Temperature != nil {
			params.Temperature = openai.Float(float64(*req.Config.Temperature))
		}
		if req.Config.TopP != nil {
			params.TopP = openai.Float(float64(*req.Config.TopP))
		}
		if req.Config.MaxOutputTokens > 0 {
			params.MaxTokens = openai.Int(int64(req.Config.MaxOutputTokens))
		}
		if len(req.Config.StopSequences) > 0 {
			if len(req.Config.StopSequences) == 1 {
				params.Stop = openai.ChatCompletionNewParamsStopUnion{
					OfString: openai.String(req.Config.StopSequences[0]),
				}
			} else {
				params.Stop = openai.ChatCompletionNewParamsStopUnion{
					OfStringArray: req.Config.StopSequences,
				}
			}
		}
	}

	// Convert tools if present
	if len(req.Tools) > 0 {
		tools, err := m.convertTools(req.Tools)
		if err != nil {
			return nil, fmt.Errorf("failed to convert tools: %w", err)
		}
		params.Tools = tools
	}

	// Call OpenAI API
	completion, err := m.client.Chat.Completions.New(ctx, params)
	if err != nil {
		return nil, fmt.Errorf("openai api call failed: %w", err)
	}

	// Convert response back to ADK format
	return m.convertToLLMResponse(completion)
}

// convertToOpenAIMessages converts ADK contents to OpenAI messages.
func (m *openaiModel) convertToOpenAIMessages(req *model.LLMRequest) ([]openai.ChatCompletionMessageParamUnion, error) {
	messages := []openai.ChatCompletionMessageParamUnion{}

	// Add system instruction if present
	if req.Config != nil && req.Config.SystemInstruction != nil {
		for _, part := range req.Config.SystemInstruction.Parts {
			if part.Text != "" {
				messages = append(messages, openai.DeveloperMessage(part.Text))
			}
		}
	}

	// Convert conversation history
	for _, content := range req.Contents {
		switch content.Role {
		case "user":
			// Extract text and function responses
			var textParts []string
			var functionResponses []*genai.FunctionResponse

			for _, part := range content.Parts {
				if part.Text != "" {
					textParts = append(textParts, part.Text)
				} else if part.FunctionResponse != nil {
					functionResponses = append(functionResponses, part.FunctionResponse)
				}
			}

			// If there are function responses, convert them to tool messages
			if len(functionResponses) > 0 {
				for _, fnResp := range functionResponses {
					// Convert the response to a JSON string
					resultJSON, _ := json.Marshal(fnResp.Response)
					messages = append(messages, openai.ToolMessage(string(resultJSON), fnResp.ID))
				}
			}

			// Add user text message if present
			if len(textParts) > 0 {
				text := ""
				for i, t := range textParts {
					if i > 0 {
						text += "\n"
					}
					text += t
				}
				messages = append(messages, openai.UserMessage(text))
			}

		case "model":
			// Check if this is a tool call or regular response
			var textParts []string
			var functionCalls []*genai.FunctionCall

			for _, part := range content.Parts {
				if part.Text != "" {
					textParts = append(textParts, part.Text)
				} else if part.FunctionCall != nil {
					functionCalls = append(functionCalls, part.FunctionCall)
				}
			}

			// If there are function calls, create assistant message with tool calls
			if len(functionCalls) > 0 {
				toolCalls := []openai.ChatCompletionMessageFunctionToolCallParam{}
				for _, fnCall := range functionCalls {
					// Convert args map to JSON string
					argsJSON, _ := json.Marshal(fnCall.Args)
					toolCalls = append(toolCalls, openai.ChatCompletionMessageFunctionToolCallParam{
						ID: fnCall.ID,
						Function: openai.ChatCompletionMessageFunctionToolCallFunctionParam{
							Name:      fnCall.Name,
							Arguments: string(argsJSON),
						},
					})
				}

				var contentStr string
				if len(textParts) > 0 {
					for i, t := range textParts {
						if i > 0 {
							contentStr += "\n"
						}
						contentStr += t
					}
				}

				// Create assistant message with tool calls
				assistantParam := openai.ChatCompletionAssistantMessageParam{
					Content: openai.ChatCompletionAssistantMessageParamContentUnion{
						OfString: openai.String(contentStr),
					},
				}
				// Convert to tool call union params
				unionToolCalls := []openai.ChatCompletionMessageToolCallUnionParam{}
				for _, tc := range toolCalls {
					unionToolCalls = append(unionToolCalls, openai.ChatCompletionMessageToolCallUnionParam{
						OfFunction: &tc,
					})
				}
				assistantParam.ToolCalls = unionToolCalls

				messages = append(messages, openai.ChatCompletionMessageParamUnion{
					OfAssistant: &assistantParam,
				})
			} else if len(textParts) > 0 {
				// Regular assistant text message
				text := ""
				for i, t := range textParts {
					if i > 0 {
						text += "\n"
					}
					text += t
				}
				messages = append(messages, openai.AssistantMessage(text))
			}
		}
	}

	return messages, nil
}

// convertTools converts ADK tools to OpenAI format.
func (m *openaiModel) convertTools(tools map[string]any) ([]openai.ChatCompletionToolUnionParam, error) {
	result := []openai.ChatCompletionToolUnionParam{}

	for _, tool := range tools {
		// ADK tools are FunctionDeclaration objects
		if fnDecl, ok := tool.(*genai.FunctionDeclaration); ok {
			// Convert parameters schema
			var params shared.FunctionParameters
			if fnDecl.Parameters != nil {
				// The schema is already in JSON Schema format
				params = shared.FunctionParameters{
					"type":       fnDecl.Parameters.Type,
					"properties": fnDecl.Parameters.Properties,
				}
				if len(fnDecl.Parameters.Required) > 0 {
					params["required"] = fnDecl.Parameters.Required
				}
			}

			result = append(result, openai.ChatCompletionFunctionTool(shared.FunctionDefinitionParam{
				Name:        fnDecl.Name,
				Description: openai.String(fnDecl.Description),
				Parameters:  params,
			}))
		}
	}

	return result, nil
}

// convertToLLMResponse converts OpenAI response to ADK format.
func (m *openaiModel) convertToLLMResponse(completion *openai.ChatCompletion) (*model.LLMResponse, error) {
	if len(completion.Choices) == 0 {
		return nil, fmt.Errorf("no choices in response")
	}

	choice := completion.Choices[0]
	content := &genai.Content{
		Role: "model",
	}

	// Add text content if present
	if choice.Message.Content != "" {
		content.Parts = append(content.Parts, genai.NewPartFromText(choice.Message.Content))
	}

	// Add tool calls if present
	if len(choice.Message.ToolCalls) > 0 {
		for _, toolCall := range choice.Message.ToolCalls {
			// Extract function tool call
			var fnName, fnArgs, fnID string
			if toolCall.Function.Name != "" {
				fnName = toolCall.Function.Name
				fnArgs = toolCall.Function.Arguments
				fnID = toolCall.ID
			}

			if fnName != "" {
				// Parse the arguments JSON
				var args map[string]any
				if err := json.Unmarshal([]byte(fnArgs), &args); err != nil {
					// If parsing fails, use raw string
					args = map[string]any{
						"arguments": fnArgs,
					}
				}

				part := genai.NewPartFromFunctionCall(fnName, args)
				// Set the ID manually since NewPartFromFunctionCall doesn't support it
				if part.FunctionCall != nil {
					part.FunctionCall.ID = fnID
				}
				content.Parts = append(content.Parts, part)
			}
		}
	}

	// Convert usage metadata
	var usageMetadata *genai.GenerateContentResponseUsageMetadata
	if completion.Usage.TotalTokens > 0 {
		usageMetadata = &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:     int32(completion.Usage.PromptTokens),
			CandidatesTokenCount: int32(completion.Usage.CompletionTokens),
			TotalTokenCount:      int32(completion.Usage.TotalTokens),
		}
	}

	// Map finish reason
	finishReason := genai.FinishReasonUnspecified
	switch choice.FinishReason {
	case "stop":
		finishReason = genai.FinishReasonStop
	case "length":
		finishReason = genai.FinishReasonMaxTokens
	case "tool_calls":
		finishReason = genai.FinishReasonStop
	case "content_filter":
		finishReason = genai.FinishReasonSafety
	}

	return &model.LLMResponse{
		Content:       content,
		UsageMetadata: usageMetadata,
		TurnComplete:  true,
		FinishReason:  finishReason,
	}, nil
}
