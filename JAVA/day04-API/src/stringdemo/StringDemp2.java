package stringdemo;

import java.util.Scanner;

public class StringDemp2 {
    public static void main(String[] args) {
        System.out.println("=====验证码生成器=====");
        Scanner sc = new Scanner(System.in);
        System.out.println("请输入验证码的长度:");
        int length = sc.nextInt();
        System.out.println(length + "位验证码: " + generateCode(length));
    }

    public static String generateCode(int length) {
        String chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
        StringBuilder code = new StringBuilder();

        for (int i = 0; i < length; i++) {
            int index = (int)(Math.random()*chars.length());
            code.append(chars.charAt(index));
        }

        return code.toString();
    }
}