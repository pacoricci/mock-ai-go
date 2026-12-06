package decision_test

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"math"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/pacoricci/mock-ai-go/internal/decision"
	"github.com/pacoricci/mock-ai-go/internal/model"
)

func TestNewMockModelValidationAndDefaults(t *testing.T) {
	m, err := decision.NewMockModel("")
	if err != nil {
		t.Fatalf("NewMockModel(\"\") error = %v", err)
	}
	if m.Info().ID != decision.DefaultModelID || m.Info().Kind != model.KindDecision {
		t.Fatalf("Info() = %+v", m.Info())
	}

	if _, err := decision.NewMockModel("   "); err == nil {
		t.Fatal("NewMockModel(blank) error = nil, want non-nil")
	}
	if _, err := decision.NewMockModel(string([]byte{0xff})); err == nil {
		t.Fatal("NewMockModel(invalid UTF-8) error = nil, want non-nil")
	}
}

func TestMockModelDecideAllPrimitivesAndInvariants(t *testing.T) {
	m, err := decision.NewMockModel("mock-decision-model")
	if err != nil {
		t.Fatal(err)
	}

	pngBase64 := base64.StdEncoding.EncodeToString([]byte("fake-png-bytes"))
	req := decision.Request{
		State: json.RawMessage(`{"ticket":"Checkout blank screen","screenshot":"img_1"}`),
		Assets: map[string]decision.ImageAsset{
			"img_1": {
				Type:       "image",
				Format:     "png",
				DataBase64: pngBase64,
			},
		},
		Questions: map[string]decision.Question{
			"is_bug": {
				Type:            decision.QuestionTypeNoul,
				HasInstructions: true,
				Instructions:    json.RawMessage(`"Is this a software defect?"`),
				HasCriteria:     true,
				NoulCriteria: &decision.NoulCriteria{
					HasTrue:  true,
					True:     json.RawMessage(`"Broken behavior"`),
					HasFalse: true,
					False:    json.RawMessage(`"Feature request or question"`),
				},
			},
			"team": {
				Type:            decision.QuestionTypeChoice,
				HasInstructions: true,
				Instructions:    json.RawMessage(`"Which team owns this?"`),
				HasCriteria:     true,
				ChoiceCriteria: map[string]json.RawMessage{
					"payments": json.RawMessage(`"Billing and checkout"`),
					"frontend": json.RawMessage(`"UI rendering"`),
					"account":  json.RawMessage(`"Login and access"`),
				},
			},
			"urgency": {
				Type:            decision.QuestionTypeScore,
				HasInstructions: true,
				Instructions:    json.RawMessage(`"How urgent is this?"`),
				HasCriteria:     true,
				ScoreCriteria: []json.RawMessage{
					json.RawMessage(`"Can wait"`),
					json.RawMessage(`"This week"`),
					json.RawMessage(`"Blocking revenue"`),
				},
			},
			"error_region": {
				Type:            decision.QuestionTypeBox,
				HasInstructions: true,
				Instructions:    json.RawMessage(`"Locate the error banner in img_1"`),
			},
		},
	}

	res, err := m.Decide(context.Background(), req)
	if err != nil {
		t.Fatalf("Decide() error = %v", err)
	}

	if len(res.Answers) != 4 {
		t.Fatalf("len(Answers) = %d, want 4", len(res.Answers))
	}
	if res.Usage.InputTokens <= 0 || res.Usage.OutputTokens != 0 || res.Usage.Cost != 0 {
		t.Fatalf("Usage = %+v", res.Usage)
	}

	// Verify noul answer.
	noulAns := res.Answers["is_bug"]
	if noulAns.Type != decision.QuestionTypeNoul || noulAns.Noul == nil {
		t.Fatalf("noul answer = %+v", noulAns)
	}
	if *noulAns.Noul < 0 || *noulAns.Noul > 1 {
		t.Fatalf("noul probability = %v, want [0,1]", *noulAns.Noul)
	}

	// Verify choice answer.
	choiceAns := res.Answers["team"]
	if choiceAns.Type != decision.QuestionTypeChoice || choiceAns.Confidence == nil {
		t.Fatalf("choice answer = %+v", choiceAns)
	}
	if _, ok := choiceAns.Probabilities[choiceAns.Choice]; !ok {
		t.Fatalf("choice %q not in probabilities %v", choiceAns.Choice, choiceAns.Probabilities)
	}
	sum := 0.0
	bestProb := -1.0
	for _, p := range choiceAns.Probabilities {
		if p < 0 || p > 1 {
			t.Fatalf("choice probability %v out of [0,1]", p)
		}
		sum += p
		if p > bestProb {
			bestProb = p
		}
	}
	if math.Abs(sum-1.0) > 1e-9 {
		t.Fatalf("choice probabilities sum = %v, want 1.0", sum)
	}
	if choiceAns.Probabilities[choiceAns.Choice] < bestProb {
		t.Fatalf("selected choice %q does not have max probability", choiceAns.Choice)
	}
	if *choiceAns.Confidence < 0 || *choiceAns.Confidence > 1 {
		t.Fatalf("choice confidence = %v, want [0,1]", *choiceAns.Confidence)
	}

	// Verify score answer.
	scoreAns := res.Answers["urgency"]
	if scoreAns.Type != decision.QuestionTypeScore || scoreAns.Score == nil || scoreAns.Confidence == nil {
		t.Fatalf("score answer = %+v", scoreAns)
	}
	if *scoreAns.Score < 0 || *scoreAns.Score > 2 {
		t.Fatalf("score = %v, want [0,2]", *scoreAns.Score)
	}
	scoreSum := 0.0
	expected := 0.0
	for i := range 3 {
		k := strconv.Itoa(i)
		p, ok := scoreAns.Probabilities[k]
		if !ok {
			t.Fatalf("missing score probability key %q", k)
		}
		scoreSum += p
		expected += float64(i) * p
		if _, ok := scoreAns.Legend[k]; !ok {
			t.Fatalf("missing legend key %q", k)
		}
	}
	if math.Abs(scoreSum-1.0) > 1e-9 {
		t.Fatalf("score probabilities sum = %v, want 1.0", scoreSum)
	}
	if math.Abs(*scoreAns.Score-expected) > 1e-3 {
		t.Fatalf("score = %v, want expected value %v", *scoreAns.Score, expected)
	}

	// Verify box answer.
	boxAns := res.Answers["error_region"]
	if boxAns.Type != decision.QuestionTypeBox || boxAns.Box == nil || boxAns.Confidence == nil {
		t.Fatalf("box answer = %+v", boxAns)
	}
	b := boxAns.Box
	if b.Top < 0 || b.Top >= b.Bottom || b.Bottom > 1 || b.Left < 0 || b.Left >= b.Right || b.Right > 1 {
		t.Fatalf("invalid box coordinates: %+v", b)
	}
	if *boxAns.Confidence < 0 || *boxAns.Confidence > 1 {
		t.Fatalf("box confidence = %v, want [0,1]", *boxAns.Confidence)
	}

	// Determinism: identical call produces identical result.
	res2, err := m.Decide(context.Background(), req)
	if err != nil {
		t.Fatalf("second Decide() error = %v", err)
	}
	if !reflect.DeepEqual(res, res2) {
		t.Fatalf("Decide() not deterministic:\nfirst  = %+v\nsecond = %+v", res, res2)
	}
}

func TestMockModelDeterminismInvariance(t *testing.T) {
	m, err := decision.NewMockModel("mock-decision-model")
	if err != nil {
		t.Fatal(err)
	}

	q := decision.Question{
		Type:            decision.QuestionTypeChoice,
		HasInstructions: true,
		Instructions:    json.RawMessage(`{"b":2,"a":1}`),
		HasCriteria:     true,
		ChoiceCriteria: map[string]json.RawMessage{
			"alpha": json.RawMessage(`"First"`),
			"beta":  json.RawMessage(`"Second"`),
		},
	}
	reqA := decision.Request{
		State:     json.RawMessage(`{"z":1, "a":"hello"}`),
		Questions: map[string]decision.Question{"route": q},
	}
	// Same logical JSON with different key order and whitespace, plus an extra sibling question.
	qReordered := decision.Question{
		Type:            decision.QuestionTypeChoice,
		HasInstructions: true,
		Instructions:    json.RawMessage(`{  "a": 1, "b": 2 }`),
		HasCriteria:     true,
		ChoiceCriteria: map[string]json.RawMessage{
			"beta":  json.RawMessage(`"Second"`),
			"alpha": json.RawMessage(`"First"`),
		},
	}
	reqB := decision.Request{
		State: json.RawMessage(`{ "a" : "hello" , "z" : 1 }`),
		Questions: map[string]decision.Question{
			"route": qReordered,
			"other": {Type: decision.QuestionTypeNoul},
		},
	}

	resA, err := m.Decide(context.Background(), reqA)
	if err != nil {
		t.Fatal(err)
	}
	resB, err := m.Decide(context.Background(), reqB)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(resA.Answers["route"], resB.Answers["route"]) {
		t.Fatalf("answer differed across canonical JSON / sibling question:\nA = %+v\nB = %+v", resA.Answers["route"], resB.Answers["route"])
	}

	// Different model ID changes the answer hash.
	otherModel, err := decision.NewMockModel("other-decision-model")
	if err != nil {
		t.Fatal(err)
	}
	resOther, err := otherModel.Decide(context.Background(), reqA)
	if err != nil {
		t.Fatal(err)
	}
	if reflect.DeepEqual(resA.Answers["route"].Probabilities, resOther.Answers["route"].Probabilities) {
		t.Fatalf("different model IDs produced identical probabilities: %+v", resA.Answers["route"].Probabilities)
	}
}

func TestMockModelSingleOptionChoiceAndScore(t *testing.T) {
	m, err := decision.NewMockModel("mock-decision-model")
	if err != nil {
		t.Fatal(err)
	}
	res, err := m.Decide(context.Background(), decision.Request{
		State: json.RawMessage(`"hello"`),
		Questions: map[string]decision.Question{
			"single_choice": {
				Type:           decision.QuestionTypeChoice,
				HasCriteria:    true,
				ChoiceCriteria: map[string]json.RawMessage{"only": json.RawMessage(`"Only option"`)},
			},
			"single_score": {
				Type:          decision.QuestionTypeScore,
				HasCriteria:   true,
				ScoreCriteria: []json.RawMessage{json.RawMessage(`"Level zero"`)},
			},
		},
	})
	if err != nil {
		t.Fatalf("Decide() error = %v", err)
	}
	c := res.Answers["single_choice"]
	if c.Choice != "only" || c.Probabilities["only"] != 1.0 || *c.Confidence != 1.0 {
		t.Fatalf("single choice = %+v", c)
	}
	s := res.Answers["single_score"]
	if *s.Score != 0.0 || s.Probabilities["0"] != 1.0 || *s.Confidence != 1.0 {
		t.Fatalf("single score = %+v", s)
	}
}

func TestMockModelValidationErrors(t *testing.T) {
	m, err := decision.NewMockModel("mock-decision-model")
	if err != nil {
		t.Fatal(err)
	}
	validB64 := base64.StdEncoding.EncodeToString([]byte("img"))
	deepJSON := strings.Repeat("[", decision.MaxNestingDepth+1) + `"x"` + strings.Repeat("]", decision.MaxNestingDepth+1)

	tests := []struct {
		name      string
		req       decision.Request
		wantParam string
	}{
		{
			name:      "missing state",
			req:       decision.Request{Questions: map[string]decision.Question{"q": {Type: decision.QuestionTypeNoul}}},
			wantParam: "state",
		},
		{
			name:      "null state",
			req:       decision.Request{State: json.RawMessage(`null`), Questions: map[string]decision.Question{"q": {Type: decision.QuestionTypeNoul}}},
			wantParam: "state",
		},
		{
			name:      "numeric state",
			req:       decision.Request{State: json.RawMessage(`42`), Questions: map[string]decision.Question{"q": {Type: decision.QuestionTypeNoul}}},
			wantParam: "state",
		},
		{
			name:      "state exceeds nesting depth",
			req:       decision.Request{State: json.RawMessage(deepJSON), Questions: map[string]decision.Question{"q": {Type: decision.QuestionTypeNoul}}},
			wantParam: "state",
		},
		{
			name:      "empty questions",
			req:       decision.Request{State: json.RawMessage(`"hi"`), Questions: map[string]decision.Question{}},
			wantParam: "questions",
		},
		{
			name:      "invalid question key",
			req:       decision.Request{State: json.RawMessage(`"hi"`), Questions: map[string]decision.Question{"bad key!": {Type: decision.QuestionTypeNoul}}},
			wantParam: "questions.bad key!",
		},
		{
			name:      "unknown question type",
			req:       decision.Request{State: json.RawMessage(`"hi"`), Questions: map[string]decision.Question{"q": {Type: "unknown"}}},
			wantParam: "questions.q.type",
		},
		{
			name:      "choice missing criteria",
			req:       decision.Request{State: json.RawMessage(`"hi"`), Questions: map[string]decision.Question{"q": {Type: decision.QuestionTypeChoice}}},
			wantParam: "questions.q.criteria",
		},
		{
			name: "score null element",
			req: decision.Request{
				State: json.RawMessage(`"hi"`),
				Questions: map[string]decision.Question{
					"q": {Type: decision.QuestionTypeScore, HasCriteria: true, ScoreCriteria: []json.RawMessage{json.RawMessage(`null`)}},
				},
			},
			wantParam: "questions.q.criteria[0]",
		},
		{
			name:      "box missing instructions",
			req:       decision.Request{State: json.RawMessage(`"hi"`), Questions: map[string]decision.Question{"q": {Type: decision.QuestionTypeBox}}},
			wantParam: "questions.q.instructions",
		},
		{
			name: "box with criteria",
			req: decision.Request{
				State: json.RawMessage(`"hi"`),
				Questions: map[string]decision.Question{
					"q": {Type: decision.QuestionTypeBox, HasInstructions: true, Instructions: json.RawMessage(`"find it"`), HasCriteria: true},
				},
			},
			wantParam: "questions.q.criteria",
		},
		{
			name: "asset invalid format",
			req: decision.Request{
				State:     json.RawMessage(`"see img"`),
				Questions: map[string]decision.Question{"q": {Type: decision.QuestionTypeNoul}},
				Assets:    map[string]decision.ImageAsset{"img": {Format: "webp", DataBase64: validB64}},
			},
			wantParam: "assets.img.format",
		},
		{
			name: "asset invalid base64 with data prefix",
			req: decision.Request{
				State:     json.RawMessage(`"see img"`),
				Questions: map[string]decision.Question{"q": {Type: decision.QuestionTypeNoul}},
				Assets:    map[string]decision.ImageAsset{"img": {Format: "png", DataBase64: "data:image/png;base64," + validB64}},
			},
			wantParam: "assets.img.data_base64",
		},
		{
			name: "unused asset rejected",
			req: decision.Request{
				State:     json.RawMessage(`"no reference here"`),
				Questions: map[string]decision.Question{"q": {Type: decision.QuestionTypeNoul}},
				Assets:    map[string]decision.ImageAsset{"orphan_img": {Format: "jpeg", DataBase64: validB64}},
			},
			wantParam: "assets.orphan_img",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, decErr := m.Decide(context.Background(), tt.req)
			var valErr *decision.ValidationError
			if !errors.As(decErr, &valErr) {
				t.Fatalf("Decide() error = %v, want *decision.ValidationError", decErr)
			}
			if valErr.Param != tt.wantParam {
				t.Fatalf("ValidationError.Param = %q, want %q (message: %s)", valErr.Param, tt.wantParam, valErr.Message)
			}
		})
	}
}

func TestMockModelContextCanceledAndConcurrentSafe(t *testing.T) {
	m, err := decision.NewMockModel("mock-decision-model")
	if err != nil {
		t.Fatal(err)
	}
	req := decision.Request{
		State:     json.RawMessage(`"concurrent state"`),
		Questions: map[string]decision.Question{"ok": {Type: decision.QuestionTypeNoul}},
	}

	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := m.Decide(canceled, req); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled Decide() error = %v, want context.Canceled", err)
	}

	expected, err := m.Decide(context.Background(), req)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 16 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got, decErr := m.Decide(context.Background(), req)
			if decErr != nil {
				t.Errorf("concurrent Decide() error = %v", decErr)
				return
			}
			if !reflect.DeepEqual(got, expected) {
				t.Errorf("concurrent Decide() mismatch: %+v vs %+v", got, expected)
			}
		}()
	}
	wg.Wait()
}
