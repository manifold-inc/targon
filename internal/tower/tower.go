// Package tower
package tower

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"

	"github.com/manifold-inc/manifold-sdk/lib/utils"
)

type Tower struct {
	client *http.Client
	url    string
}

type Auctions struct {
	Auctions         map[string]Auction `json:"auctions" bson:"auctions"`
	TaoPrice         float64            `json:"tao_price" bson:"tao_price"`
	BurnDistribution map[int]int        `json:"burn_distribution" bson:"burn_distribution"`
}

type Auction struct {
	TargetCards    int `json:"target_cards" bson:"target_cards"`
	TargetPrice    int `json:"target_price" bson:"target_price"`
	MaxPrice       int `json:"max_price" bson:"max_price"`
	MinClusterSize int `json:"min_cluster_size" bson:"min_cluster_size"`
}

func NewTower(client *http.Client, url string) *Tower {
	return &Tower{
		client: client,
		url:    url,
	}
}

func (t *Tower) AuctionDetails() (*Auctions, error) {
	res, err := t.client.Get(fmt.Sprintf("%s/api/v2/auctions", t.url))
	if err != nil {
		return nil, utils.Wrap("failed sending request to tower", err)
	}
	defer func() {
		_ = res.Body.Close()
	}()
	body, err := io.ReadAll(res.Body)
	if res.StatusCode != http.StatusOK {
		return nil, utils.Wrap("non 200 status code", fmt.Errorf("%d: %s", res.StatusCode, string(body)))
	}
	if err != nil {
		return nil, utils.Wrap("failed reading body", err)
	}
	var aucDetails Auctions
	err = json.Unmarshal(body, &aucDetails)
	if err != nil {
		return nil, utils.Wrap("failed to unmarshal body", err)
	}
	if aucDetails.TaoPrice <= 0 || len(aucDetails.BurnDistribution) == 0 {
		return nil, errors.New("tower response is missing tao price or burn distribution")
	}
	return &aucDetails, nil
}
