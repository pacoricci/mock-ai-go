package openai

import (
	"fmt"
	"net/http"
	"strings"
	"unicode/utf8"

	"github.com/pacoricci/mock-ai-go/internal/chat"
	"github.com/pacoricci/mock-ai-go/internal/model"
)

const modelOwner = "mock-ai-go"

type modelObject struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
}

type modelListResponse struct {
	Object string        `json:"object"`
	Data   []modelObject `json:"data"`
}

type modelCatalog struct {
	list []modelObject
	byID map[string]modelObject
}

func newModelCatalog(chatModels *chat.Registry, extraModels []model.Info, createdAt int64) (modelCatalog, error) {
	chatList := chatModels.List()
	catalog := modelCatalog{
		list: make([]modelObject, 0, len(chatList)+len(extraModels)),
		byID: make(map[string]modelObject, len(chatList)+len(extraModels)),
	}
	for _, info := range chatList {
		item := modelObject{
			ID:      info.ID,
			Object:  "model",
			Created: createdAt,
			OwnedBy: modelOwner,
		}
		catalog.list = append(catalog.list, item)
		catalog.byID[info.ID] = item
	}
	for _, info := range extraModels {
		if strings.TrimSpace(info.ID) == "" {
			return modelCatalog{}, fmt.Errorf("extra model ID is empty")
		}
		if !utf8.ValidString(info.ID) {
			return modelCatalog{}, fmt.Errorf("extra model ID must be valid UTF-8")
		}
		if _, exists := catalog.byID[info.ID]; exists {
			return modelCatalog{}, fmt.Errorf("duplicate model ID %q", info.ID)
		}
		item := modelObject{
			ID:      info.ID,
			Object:  "model",
			Created: createdAt,
			OwnedBy: modelOwner,
		}
		catalog.list = append(catalog.list, item)
		catalog.byID[info.ID] = item
	}
	return catalog, nil
}

func (h *Handler) listModels(w http.ResponseWriter, _ *http.Request) {
	_ = writeJSON(w, modelListResponse{
		Object: "list",
		Data:   h.models.list,
	})
}

func (h *Handler) getModel(w http.ResponseWriter, r *http.Request) {
	modelID := r.PathValue("model")
	item, found := h.models.byID[modelID]
	if !found {
		writeError(
			w,
			http.StatusNotFound,
			fmt.Sprintf("The model %q does not exist", modelID),
			"invalid_request_error",
			stringPointer("model"),
			stringPointer("model_not_found"),
		)
		return
	}
	_ = writeJSON(w, item)
}
