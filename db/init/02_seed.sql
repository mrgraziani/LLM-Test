-- Deterministic e-commerce seed data for local dev and future Golden Set evals

INSERT INTO customers (id, full_name, email, tier, created_at) VALUES
    (1, 'Ada Lovelace',     'ada@example.com',     'vip',      '2025-01-10T10:00:00Z'),
    (2, 'Alan Turing',      'alan@example.com',    'plus',     '2025-02-14T12:30:00Z'),
    (3, 'Grace Hopper',     'grace@example.com',   'vip',      '2025-03-01T09:15:00Z'),
    (4, 'Linus Torvalds',   'linus@example.com',   'standard', '2025-04-20T16:45:00Z'),
    (5, 'Margaret Hamilton','margaret@example.com','plus',     '2025-05-05T14:00:00Z');

INSERT INTO products (id, sku, name, category, price_cents, stock_qty, active) VALUES
    (1, 'KB-MECH-01',  'Mechanical Keyboard 75%',   'peripherals', 12900, 18, TRUE),
    (2, 'MS-ERGO-02',  'Wireless Ergonomic Mouse',  'peripherals',  7900, 34, TRUE),
    (3, 'MN-4K-27',    '27-inch 4K IPS Monitor',    'displays',    44900,  7, TRUE),
    (4, 'DK-USBC-04',  'USB-C Thunderbolt Dock',    'accessories', 19900, 12, TRUE),
    (5, 'HD-ANC-05',   'Noise-Cancelling Headset',  'audio',       24900,  0, TRUE),
    (6, 'CB-USBC-2M',  'Braided USB-C Cable 2m',    'accessories',  1900, 95, TRUE),
    (7, 'ST-LAPT-07',  'Aluminum Laptop Stand',     'accessories',  5900, 22, FALSE);

INSERT INTO orders (id, order_number, customer_id, status, total_cents, created_at) VALUES
    (1, 'ORD-1001', 1, 'delivered', 57800, '2025-10-01T11:00:00Z'),
    (2, 'ORD-1002', 1, 'shipped',   24900, '2025-11-12T15:20:00Z'),
    (3, 'ORD-1003', 2, 'paid',      16700, '2025-11-18T08:40:00Z'),
    (4, 'ORD-1004', 3, 'pending',   44900, '2025-11-25T19:10:00Z'),
    (5, 'ORD-1005', 4, 'cancelled',  7900, '2025-11-20T13:05:00Z'),
    (6, 'ORD-1006', 5, 'delivered', 21800, '2025-11-10T17:30:00Z');

INSERT INTO order_items (order_id, product_id, quantity, unit_price_cents) VALUES
    (1, 1, 1, 12900),
    (1, 3, 1, 44900),
    (2, 5, 1, 24900),
    (3, 1, 1, 12900),
    (3, 6, 2,  1900),
    (4, 3, 1, 44900),
    (5, 2, 1,  7900),
    (6, 4, 1, 19900),
    (6, 6, 1,  1900);

SELECT setval(pg_get_serial_sequence('customers', 'id'), (SELECT MAX(id) FROM customers));
SELECT setval(pg_get_serial_sequence('products', 'id'), (SELECT MAX(id) FROM products));
SELECT setval(pg_get_serial_sequence('orders', 'id'), (SELECT MAX(id) FROM orders));
SELECT setval(pg_get_serial_sequence('order_items', 'id'), (SELECT MAX(id) FROM order_items));
