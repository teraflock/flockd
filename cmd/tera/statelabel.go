package main

// stateLabel is the word people are shown for a governor state. The
// API's value for a node that accepts requests is "serving" and stays
// so (apps and scripts read it); on screen it is "ready", because
// "serving" reads as "working right now", and whether the node is
// working is a separate fact (`now`, `tera top`). Every other state is
// shown as the API names it.
func stateLabel(state string) string {
	if state == "serving" {
		return "ready"
	}
	return state
}
