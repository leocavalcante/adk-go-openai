// Package main provides a Hello World example of using Google's ADK Go with
// an OpenAI-compatible API (powered by LiteLLM in this case).
package main

import (
	"context"
	"log"

	"adk-go-openai/openai"

	"google.golang.org/adk/agent"
	"google.golang.org/adk/agent/llmagent"
	"google.golang.org/adk/cmd/launcher"
	"google.golang.org/adk/cmd/launcher/full"
	"os"
)

func main() {
	ctx := context.Background()

	// Create the OpenAI-compatible model (reads OPENAI_API_KEY and OPENAI_BASE_URL from env)
	// In this case, OPENAI_BASE_URL points to LiteLLM proxy
	m := openai.NewModel("gemini-2.5-pro")

	// Create a simple greeting agent
	a, err := llmagent.New(llmagent.Config{
		Name:        "hello_agent",
		Model:       m,
		Description: "A friendly greeting agent powered by LiteLLM and ADK Go.",
		Instruction: "You are a friendly and helpful assistant. Greet users warmly and help them with their questions.",
	})
	if err != nil {
		log.Fatalf("Failed to create agent: %v", err)
	}

	// Use the ADK launcher for CLI and web UI support
	config := &launcher.Config{
		AgentLoader: agent.NewSingleLoader(a),
	}

	l := full.NewLauncher()
	if err = l.Execute(ctx, config, os.Args[1:]); err != nil {
		log.Fatalf("Run failed: %v\n\n%s", err, l.CommandLineSyntax())
	}
}
