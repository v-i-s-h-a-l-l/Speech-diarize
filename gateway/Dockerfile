FROM nginx:stable-alpine
COPY gateway/nginx.conf /etc/nginx/conf.d/default.conf
COPY web/ /usr/share/nginx/html/
COPY samples/ /usr/share/nginx/html/samples/
