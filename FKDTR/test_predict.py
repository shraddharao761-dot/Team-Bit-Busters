from app import app
import traceback

if __name__ == '__main__':
    try:
        with app.test_client() as c:
            resp = c.post('/predict', json={'text': 'This product is amazing and changed my life!'})
            print('Status code:', resp.status_code)
            print('Response headers:', resp.headers)
            print('Response body:')
            print(resp.get_data(as_text=True))
    except Exception as e:
        print('Exception while calling predict:')
        traceback.print_exc()
