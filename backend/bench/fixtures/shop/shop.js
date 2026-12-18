// ShopKart fixture: catalogue, header and cart helpers shared by its pages.
const PRODUCTS = [
  { id: "mouse-wl", name: "Wireless Mouse M185", price: 599, rating: "4.4" },
  { id: "mouse-gm", name: "Gaming Mouse RGB Wired", price: 1149, rating: "4.1" },
  { id: "cable-1m", name: "USB-C Cable 1m", price: 249, rating: "4.2" },
  { id: "cable-2m", name: "USB-C Cable 2m Braided", price: 399, rating: "4.5" },
  { id: "bottle-1l", name: "Steel Water Bottle 1L", price: 449, rating: "4.3" },
  { id: "lamp-desk", name: "LED Desk Lamp", price: 899, rating: "4.0" },
];
const ORDERS = [
  { id: "402-7718", item: "Steel Water Bottle 1L", placed: "5 Dec", status: "Arriving tomorrow by 9 PM" },
  { id: "402-5521", item: "Wireless Mouse M185", placed: "24 Nov", status: "Delivered on 28 Nov" },
  { id: "402-1034", item: "LED Desk Lamp", placed: "2 Nov", status: "Returned — refund completed" },
];

function cartCount() {
  return Object.values(FixtureState.read().shop_cart).reduce((a, b) => a + b, 0);
}

function renderHeader() {
  const header = document.createElement("header");
  header.className = "bar";
  header.style.background = "#232f3e";
  header.innerHTML =
    '<h1><a href="index.html">ShopKart</a></h1>' +
    '<form id="search-form" style="display:flex;gap:6px;flex:1">' +
    '<input id="search-box" type="search" placeholder="Search products" style="flex:1" autocomplete="off">' +
    '<button id="search-button" class="warn" type="submit">Search</button></form>' +
    '<a id="nav-orders" href="orders.html">Orders</a>' +
    '<a id="nav-cart" href="cart.html">Cart (' + cartCount() + ")</a>" +
    '<a id="nav-signin" href="signin.html">Sign in</a>';
  document.body.prepend(header);
  document.getElementById("search-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const query = document.getElementById("search-box").value.trim();
    window.location.href = "index.html?q=" + encodeURIComponent(query);
  });
}

function addToCart(productId) {
  FixtureState.update((state) => {
    state.shop_cart[productId] = (state.shop_cart[productId] || 0) + 1;
  });
  document.getElementById("nav-cart").textContent = "Cart (" + cartCount() + ")";
}
