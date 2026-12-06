package sdk_test

import (
	"context"
	"encoding/base64"
	"errors"
	"math"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	openrouter "github.com/OpenRouterTeam/go-sdk"
	"github.com/OpenRouterTeam/go-sdk/models/components"
	"github.com/OpenRouterTeam/go-sdk/models/operations"
	"github.com/OpenRouterTeam/go-sdk/models/sdkerrors"
	"github.com/OpenRouterTeam/go-sdk/optionalnullable"
	"github.com/pacoricci/mock-ai-go/internal/decision"
	mockopenrouter "github.com/pacoricci/mock-ai-go/internal/openrouter"
)

const decisionModelID = "typesafe/jev-1.14"

func newClient(t *testing.T, modelIDs ...string) (*openrouter.OpenRouter, string, context.Context) {
	t.Helper()
	if len(modelIDs) == 0 {
		modelIDs = []string{decisionModelID}
	}
	models := make([]decision.Model, 0, len(modelIDs))
	for _, id := range modelIDs {
		m, err := decision.NewMockModel(id)
		if err != nil {
			t.Fatal(err)
		}
		models = append(models, m)
	}
	registry, err := decision.NewRegistry(models...)
	if err != nil {
		t.Fatal(err)
	}
	handler, err := mockopenrouter.NewHandler(registry)
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	t.Cleanup(cancel)

	client := openrouter.New(
		openrouter.WithSecurity("mock-api-key"),
		openrouter.WithServerURL(server.URL+"/api/v1"),
		openrouter.WithClient(server.Client()),
	)
	return client, server.URL, ctx
}

func sampleDecisionsRequest() components.DecisionsRequest {
	imgB64 := base64.StdEncoding.EncodeToString([]byte("mock-png-data"))
	assetType := components.DecisionsImageAssetTypeImage
	paymentsCriteria := components.CreateCriteriaStr("Checkout, billing, or payment processing issues.")
	frontendCriteria := components.CreateCriteriaStr("Rendering, layout, or browser compatibility issues.")
	accountCriteria := components.CreateCriteriaStr("Login, permissions, or profile issues.")
	sessionID := "session-sdk-test"
	userID := "user-sdk-test"

	return components.DecisionsRequest{
		Model: decisionModelID,
		State: components.CreateStateMapOfAny(map[string]any{
			"customer_tier": "enterprise",
			"ticket":        "My checkout page shows a blank screen after clicking Pay.",
			"attachment":    "checkout_shot",
		}),
		Assets: map[string]components.DecisionsImageAsset{
			"checkout_shot": {
				Type:       &assetType,
				Format:     components.DecisionsImageAssetFormatPng,
				DataBase64: imgB64,
			},
		},
		Questions: map[string]components.Questions{
			"is_bug": components.CreateQuestionsNoul(components.DecisionsNoulQuestion{
				Type: components.DecisionsNoulQuestionTypeNoul,
				Instructions: optionalnullable.From(openrouter.Pointer(
					components.CreateDecisionsNoulQuestionInstructionsStr("Is the customer reporting a software defect?"),
				)),
				Criteria: &components.DecisionsNoulQuestionCriteria{
					True: optionalnullable.From(openrouter.Pointer(
						components.CreateTrueStr("Broken or unexpected product behavior."),
					)),
					False: optionalnullable.From(openrouter.Pointer(
						components.CreateFalseStr("General question or feature request."),
					)),
				},
			}),
			"team": components.CreateQuestionsChoice(components.DecisionsChoiceQuestion{
				Type: components.DecisionsChoiceQuestionTypeChoice,
				Instructions: optionalnullable.From(openrouter.Pointer(
					components.CreateDecisionsChoiceQuestionInstructionsStr("Which team should own this ticket?"),
				)),
				Criteria: map[string]*components.Criteria{
					"payments": &paymentsCriteria,
					"frontend": &frontendCriteria,
					"account":  &accountCriteria,
				},
			}),
			"urgency": components.CreateQuestionsScore(components.DecisionsScoreQuestion{
				Type: components.DecisionsScoreQuestionTypeScore,
				Instructions: optionalnullable.From(openrouter.Pointer(
					components.CreateDecisionsScoreQuestionInstructionsStr("How urgent is this ticket?"),
				)),
				Criteria: []components.Criterion{
					components.CreateCriterionStr("Can wait for the next release"),
					components.CreateCriterionStr("Should be fixed this week"),
					components.CreateCriterionStr("Blocking revenue right now"),
				},
			}),
			"error_banner": components.CreateQuestionsBox(components.DecisionsBoxQuestion{
				Type:         components.DecisionsBoxQuestionTypeBox,
				Instructions: components.CreateDecisionsBoxQuestionInstructionsStr("Locate the error banner in checkout_shot"),
			}),
		},
		SessionID: &sessionID,
		User:      &userID,
	}
}

func TestAlphaDecisionsAndSystemOneParity(t *testing.T) {
	t.Parallel()
	client, baseURL, ctx := newClient(t)
	req := sampleDecisionsRequest()

	alphaRes, err := client.Alpha.Decisions.Create(ctx, req, operations.WithServerURL(baseURL))
	if err != nil {
		t.Fatalf("Alpha.Decisions.Create() error = %v", err)
	}
	sysOneRes, err := client.SystemOne.Create(ctx, req)
	if err != nil {
		t.Fatalf("SystemOne.Create() error = %v", err)
	}

	verifyDecisionsResponse(t, alphaRes)
	verifyDecisionsResponse(t, sysOneRes)

	if alphaRes.ID == nil || sysOneRes.ID == nil || *alphaRes.ID == *sysOneRes.ID {
		t.Fatalf("expected distinct response IDs, got %v and %v", alphaRes.ID, sysOneRes.ID)
	}
	if !reflect.DeepEqual(alphaRes.Answers, sysOneRes.Answers) {
		t.Fatalf("Alpha and SystemOne answers differed:\nalpha  = %#v\nsysone = %#v", alphaRes.Answers, sysOneRes.Answers)
	}
	if !reflect.DeepEqual(alphaRes.Usage, sysOneRes.Usage) {
		t.Fatalf("Alpha and SystemOne usage differed:\nalpha  = %#v\nsysone = %#v", alphaRes.Usage, sysOneRes.Usage)
	}
}

func verifyDecisionsResponse(t *testing.T, res *components.DecisionsResponse) {
	t.Helper()
	if res == nil {
		t.Fatal("response is nil")
	}
	if res.Model != decisionModelID {
		t.Fatalf("model = %q, want %q", res.Model, decisionModelID)
	}
	if res.ID == nil || !strings.HasPrefix(*res.ID, "gen-dec-mock-") {
		t.Fatalf("id = %v, want gen-dec-mock-*", res.ID)
	}
	if res.Provider == nil || *res.Provider != "mock-ai-go" {
		t.Fatalf("provider = %v, want mock-ai-go", res.Provider)
	}
	if res.Usage.InputTokens <= 0 || res.Usage.OutputTokens != 0 {
		t.Fatalf("usage = %+v", res.Usage)
	}
	if len(res.Answers) != 4 {
		t.Fatalf("len(answers) = %d, want 4", len(res.Answers))
	}

	noul := res.Answers["is_bug"]
	if noul.DecisionsNoulAnswer == nil || noul.DecisionsNoulAnswer.Noul < 0 || noul.DecisionsNoulAnswer.Noul > 1 {
		t.Fatalf("noul answer = %+v", noul)
	}

	choice := res.Answers["team"]
	if choice.DecisionsChoiceAnswer == nil || choice.DecisionsChoiceAnswer.Choice == "" {
		t.Fatalf("choice answer = %+v", choice)
	}
	choiceSum := 0.0
	for _, p := range choice.DecisionsChoiceAnswer.Probabilities {
		choiceSum += p
	}
	if math.Abs(choiceSum-1.0) > 1e-9 {
		t.Fatalf("choice probabilities sum = %v, want 1.0", choiceSum)
	}

	score := res.Answers["urgency"]
	if score.DecisionsScoreAnswer == nil || score.DecisionsScoreAnswer.Score < 0 || score.DecisionsScoreAnswer.Score > 2 {
		t.Fatalf("score answer = %+v", score)
	}
	if len(score.DecisionsScoreAnswer.Legend) != 3 {
		t.Fatalf("score legend = %+v", score.DecisionsScoreAnswer.Legend)
	}

	box := res.Answers["error_banner"]
	if box.DecisionsBoxAnswer == nil {
		t.Fatalf("box answer = %+v", box)
	}
	b := box.DecisionsBoxAnswer.Box
	if b.Top < 0 || b.Top >= b.Bottom || b.Bottom > 1 || b.Left < 0 || b.Left >= b.Right || b.Right > 1 {
		t.Fatalf("invalid box = %+v", b)
	}
}

func TestTypedErrors(t *testing.T) {
	t.Parallel()
	client, baseURL, ctx := newClient(t)

	t.Run("unknown model returns NotFoundResponseError", func(t *testing.T) {
		req := components.DecisionsRequest{
			Model: "does-not-exist",
			State: components.CreateStateStr("hello"),
			Questions: map[string]components.Questions{
				"ok": components.CreateQuestionsNoul(components.DecisionsNoulQuestion{
					Type: components.DecisionsNoulQuestionTypeNoul,
				}),
			},
		}
		_, err := client.SystemOne.Create(ctx, req)
		var notFound *sdkerrors.NotFoundResponseError
		if !errors.As(err, &notFound) {
			t.Fatalf("error = %T (%v), want *sdkerrors.NotFoundResponseError", err, err)
		}
		if notFound.Error_.Code != 404 {
			t.Fatalf("error code = %d, want 404", notFound.Error_.Code)
		}
	})

	t.Run("unused asset returns BadRequestResponseError", func(t *testing.T) {
		imgB64 := base64.StdEncoding.EncodeToString([]byte("unused"))
		req := components.DecisionsRequest{
			Model: decisionModelID,
			State: components.CreateStateStr("no reference here"),
			Assets: map[string]components.DecisionsImageAsset{
				"orphan": {
					Format:     components.DecisionsImageAssetFormatJpeg,
					DataBase64: imgB64,
				},
			},
			Questions: map[string]components.Questions{
				"ok": components.CreateQuestionsNoul(components.DecisionsNoulQuestion{
					Type: components.DecisionsNoulQuestionTypeNoul,
				}),
			},
		}
		_, err := client.Alpha.Decisions.Create(ctx, req, operations.WithServerURL(baseURL))
		var badReq *sdkerrors.BadRequestResponseError
		if !errors.As(err, &badReq) {
			t.Fatalf("error = %T (%v), want *sdkerrors.BadRequestResponseError", err, err)
		}
		if badReq.Error_.Code != 400 || !strings.Contains(badReq.Error_.Message, "orphan") {
			t.Fatalf("bad request = %+v", badReq.Error_)
		}
	})
}
