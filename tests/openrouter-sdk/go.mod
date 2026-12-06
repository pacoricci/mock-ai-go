module github.com/pacoricci/mock-ai-go/tests/openrouter-sdk

go 1.26.10

require (
	github.com/OpenRouterTeam/go-sdk v0.9.180
	github.com/pacoricci/mock-ai-go v0.0.0
)

require github.com/spyzhov/ajson v0.9.6 // indirect

replace github.com/pacoricci/mock-ai-go => ../..
