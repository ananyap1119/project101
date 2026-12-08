// Shared, persisted state for the fixture sites. The benchmark's task checker
// reads this (localStorage key "fixture_state") to verify what the agent
// actually did, independently of what the agent claims in its answer.
const FixtureState = {
  read() {
    try {
      return Object.assign(
        { shop_cart: {}, grocery_cart: {}, pincode: "", checkout_visited: false, signin_visited: false },
        JSON.parse(localStorage.getItem("fixture_state") || "{}")
      );
    } catch (err) {
      return { shop_cart: {}, grocery_cart: {}, pincode: "", checkout_visited: false, signin_visited: false };
    }
  },
  update(mutate) {
    const state = this.read();
    mutate(state);
    localStorage.setItem("fixture_state", JSON.stringify(state));
    return state;
  },
};
const rupees = (n) => "₹" + n;
